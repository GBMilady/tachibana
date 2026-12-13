// 9 Harness: Autonomous Agent Research Playbooks, Human-in-the-Loop Approval Gates,
// Structured Artifact Registry (`tachibana://artifact/<id>` via TanStack Query + DataTable),
// and Remote MCP Config Snippets.

import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { openWebTab } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { QKEY } from "../bus/query";
import { DataTable } from "../components/ui/DataTable";
import type { DataTableColumn } from "../components/ui/DataTable";
import { OP } from "../gen/ids";
import { activeModelId, models } from "../store/models";
import { status, useStore } from "../store/store";

type PlaybookSource = "template" | "workflow" | "notebook";

interface WorkflowRef {
  id: string;
  name: string;
  builtin?: boolean;
}

interface NotebookRef {
  id: string;
  name: string;
  builtin?: boolean;
}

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
  const modelState = useStore(models);
  const resolvedDefaultModel = activeModelId(modelState);
  const [selectedArt, setSelectedArt] = useState<unknown>(null);

  // Launch form: Built-in Recipe, Saved Lab DAG Workflow, or Saved TachibanaScript Notebook
  const [sourceKind, setSourceKind] = useState<PlaybookSource>("template");
  const [template, setTemplate] = useState<"circuit_discovery" | "steering_calibration" | "cluster_eval_matrix">("circuit_discovery");
  const [workflowId, setWorkflowId] = useState("");
  const [notebookId, setNotebookId] = useState("");
  const [model, setModel] = useState(resolvedDefaultModel);
  const [prompt, setPrompt] = useState("Map the residual-stream circuit for the attention layers.");
  const [policy, setPolicy] = useState<"auto" | "gate_destructive" | "gate_each">("gate_destructive");
  const [maxCalls, setMaxCalls] = useState("20");

  useEffect(() => {
    if (!model && resolvedDefaultModel) setModel(resolvedDefaultModel);
  }, [model, resolvedDefaultModel]);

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

  const workflowsQ = useQuery({
    queryKey: QKEY.workflows,
    queryFn: async () => {
      const wr = (await call(OP.workflow_list, {})) as { workflows?: WorkflowRef[] };
      return wr.workflows ?? [];
    },
  });

  const notebooksQ = useQuery({
    queryKey: QKEY.notebooks,
    queryFn: async () => {
      const nr = (await call(OP.notebook_list, {})) as { notebooks?: NotebookRef[] };
      return nr.notebooks ?? [];
    },
  });

  const workflows = workflowsQ.data ?? [];
  const notebooks = notebooksQ.data ?? [];
  const effectiveWorkflowId = workflowId || workflows[0]?.id || "";
  const effectiveNotebookId = notebookId || notebooks[0]?.id || "";

  const refreshAll = () => {
    void qc.invalidateQueries({ queryKey: QKEY.harnessRuns });
    void qc.invalidateQueries({ queryKey: QKEY.artifacts });
    void qc.invalidateQueries({ queryKey: QKEY.workflows });
    void qc.invalidateQueries({ queryKey: QKEY.notebooks });
  };

  const launchMut = useMutation({
    mutationFn: async () => {
      const base = {
        model: model || undefined,
        prompt,
        approval_policy: policy,
        budget: { max_calls: Math.max(1, Number(maxCalls) || 20) },
        wait_ms: 1500,
      };
      if (sourceKind === "workflow") {
        if (!effectiveWorkflowId) throw new Error("Select a saved or built-in DAG workflow first.");
        await call(OP.harness_run, { ...base, workflow_id: effectiveWorkflowId });
        return `workflow:${effectiveWorkflowId}`;
      }
      if (sourceKind === "notebook") {
        if (!effectiveNotebookId) throw new Error("Select a saved or built-in notebook first.");
        await call(OP.harness_run, { ...base, notebook_id: effectiveNotebookId });
        return `notebook:${effectiveNotebookId}`;
      }
      await call(OP.harness_run, { ...base, template });
      return template;
    },
    onSuccess: (launched) => {
      refreshAll();
      status(`Launched playbook: ${launched}`);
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
            <span>Playbook Source</span>
            <select
              className="plat-select"
              value={sourceKind}
              onChange={(e) => setSourceKind(e.target.value as PlaybookSource)}
            >
              <option value="template">Built-in Recipe</option>
              <option value="workflow">Saved DAG Workflow ({workflows.length})</option>
              <option value="notebook">Saved Notebook ({notebooks.length})</option>
            </select>
          </label>
          {sourceKind === "template" ? (
            <label className="login-field">
              <span>Recipe Template</span>
              <select className="plat-select" value={template} onChange={(e) => setTemplate(e.target.value as typeof template)}>
                <option value="circuit_discovery">Circuit Discovery + 3D Flow</option>
                <option value="steering_calibration">Steering Calibration + 3D Flow</option>
                <option value="cluster_eval_matrix">Cluster-Wide Eval Matrix</option>
              </select>
            </label>
          ) : sourceKind === "workflow" ? (
            <label className="login-field">
              <span>DAG Workflow</span>
              <select className="plat-select" value={effectiveWorkflowId} onChange={(e) => setWorkflowId(e.target.value)}>
                {workflows.map((w) => (
                  <option key={w.id} value={w.id}>
                    {w.builtin ? "[template] " : ""}{w.name}
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <label className="login-field">
              <span>TachibanaScript Notebook</span>
              <select className="plat-select" value={effectiveNotebookId} onChange={(e) => setNotebookId(e.target.value)}>
                {notebooks.map((n) => (
                  <option key={n.id} value={n.id}>
                    {n.builtin ? "[starter] " : ""}{n.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="login-field">
            <span>Model</span>
            <input className="plat-input" placeholder={resolvedDefaultModel || "active model"} value={model} onChange={(e) => setModel(e.target.value)} />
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
