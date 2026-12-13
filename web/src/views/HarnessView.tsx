// 9 Harness: Autonomous Agent Research Playbooks, Human-in-the-Loop Approval Gates,
// Structured Artifact Registry (`tachibana://artifact/<id>` via TanStack Query + DataTable),
// and Remote MCP Config Snippets.

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { openWebTab } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { QKEY } from "../bus/query";
import { DataTable } from "../components/ui/DataTable";
import type { DataTableColumn } from "../components/ui/DataTable";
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
  const qc = useQueryClient();
  const modelList = useStore(models, (m) => m.list);
  const [selectedArt, setSelectedArt] = useState<unknown>(null);

  // Launch form
  const [template, setTemplate] = useState<"circuit_discovery" | "steering_calibration" | "cluster_eval_matrix">("circuit_discovery");
  const [model, setModel] = useState(modelList[0]?.id ?? "tiny-dense");
  const [prompt, setPrompt] = useState("Map the residual-stream circuit for the attention layers.");
  const [policy, setPolicy] = useState<"auto" | "gate_destructive" | "gate_each">("gate_destructive");
  const [maxCalls, setMaxCalls] = useState("20");

  const runsQ = useQuery({
    queryKey: QKEY.harnessRuns,
    queryFn: async () => {
      const hr = (await call(OP.harness_list, {})) as { runs?: HarnessRun[] };
      return hr.runs ?? [];
    },
  });

  const artifactsQ = useQuery({
    queryKey: QKEY.artifacts,
    queryFn: async () => {
      const ar = (await call(OP.artifacts_list, { limit: 100 })) as { artifacts?: ArtifactMeta[] };
      return ar.artifacts ?? [];
    },
  });

  const refreshAll = () => {
    void qc.invalidateQueries({ queryKey: QKEY.harnessRuns });
    void qc.invalidateQueries({ queryKey: QKEY.artifacts });
  };

  const launchMut = useMutation({
    mutationFn: async () => {
      await call(OP.harness_run, {
        template,
        model: model || undefined,
        prompt,
        approval_policy: policy,
        budget: { max_calls: Math.max(1, Number(maxCalls) || 20) },
        wait_ms: 1500,
      });
    },
    onSuccess: () => {
      refreshAll();
      status(`Launched playbook: ${template}`);
    },
    onError: (e) => status(`Launch failed: ${errorText(e)}`, "error"),
  });

  const controlMut = useMutation({
    mutationFn: async ({ runId, action }: { runId: string; action: "approve" | "reject" | "pause" | "resume" | "cancel" }) => {
      await call(OP.harness_control, { run_id: runId, action });
      return { runId, action };
    },
    onSuccess: ({ runId, action }) => {
      refreshAll();
      status(`Harness ${runId}: ${action}`);
    },
    onError: (e) => status(`Control failed: ${errorText(e)}`, "error"),
  });

  const inspectMut = useMutation({
    mutationFn: async (uri: string) => {
      const res = (await call(OP.artifact_read, { id: uri })) as unknown as { artifact: unknown };
      return res.artifact;
    },
    onSuccess: (art) => setSelectedArt(art),
    onError: (e) => status(`Artifact read failed: ${errorText(e)}`, "error"),
  });

  const runs = runsQ.data ?? [];
  const artifacts = artifactsQ.data ?? [];

  const artifactColumns = useMemo<DataTableColumn<ArtifactMeta>[]>(
    () => [
      { accessorKey: "uri", header: "URI" },
      { accessorKey: "op", header: "Op" },
      { accessorKey: "kind", header: "Kind" },
      {
        id: "action",
        header: "Action",
        enableSorting: false,
        cell: ({ row }) => (
          <button type="button" className="plat-btn" onClick={() => inspectMut.mutate(row.original.uri)}>
            Inspect
          </button>
        ),
      },
    ],
    [inspectMut],
  );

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
          <div className="plat-title">Agent Harness</div>
          <div className="plat-sub">
            Run research playbooks with budgets and approval gates, inspect their artifacts, and connect external agents over <code>/mcp</code>.
          </div>
        </div>
        <button type="button" className="plat-btn" onClick={refreshAll}>
          {runsQ.isFetching || artifactsQ.isFetching ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      <div className="plat-card">
        <div className="plat-title">Launch Playbook</div>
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
              <option value="auto">Auto (No Gates)</option>
            </select>
          </label>
          <label className="login-field">
            <span>Call Budget</span>
            <input className="plat-input" type="number" min={1} value={maxCalls} onChange={(e) => setMaxCalls(e.target.value)} />
          </label>
          <button type="button" className="plat-btn primary" disabled={launchMut.isPending} onClick={() => launchMut.mutate()}>
            {launchMut.isPending ? "Starting…" : "▸ Launch Playbook"}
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
            <div className="plat-sub">No runs yet. Launch a recipe above, or call <code>harness_run</code> over MCP.</div>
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
                      <button type="button" className="plat-btn good" onClick={() => controlMut.mutate({ runId: r.run_id, action: "approve" })}>Approve Step</button>
                      <button type="button" className="plat-btn danger" onClick={() => controlMut.mutate({ runId: r.run_id, action: "reject" })}>Reject &amp; Stop</button>
                    </div>
                  </div>
                )}
                {r.error && <div className="login-error">{r.error}</div>}
                <div className="plat-actions">
                  {r.state === "running" && <button type="button" className="plat-btn" onClick={() => controlMut.mutate({ runId: r.run_id, action: "pause" })}>Pause</button>}
                  {r.state === "paused" && <button type="button" className="plat-btn" onClick={() => controlMut.mutate({ runId: r.run_id, action: "resume" })}>Resume</button>}
                  {(r.state === "running" || r.state === "paused" || r.state === "waiting_approval") && (
                    <button type="button" className="plat-btn danger" onClick={() => controlMut.mutate({ runId: r.run_id, action: "cancel" })}>Cancel</button>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        <div className="plat-card">
          <div className="plat-card-head">
            <div className="plat-title">Structured Artifacts ({artifacts.length})</div>
            <button type="button" className="plat-btn" onClick={() => openWebTab("artifacts")}>
              Open Lineage Hub →
            </button>
          </div>
          <DataTable
            data={artifacts}
            columns={artifactColumns}
            searchPlaceholder="Filter artifacts by URI, op, kind…"
            ariaLabel="Structured artifacts table"
            emptyText="No artifacts captured yet."
            virtualized
            maxHeight={280}
            getRowId={(a) => a.id}
          />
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
