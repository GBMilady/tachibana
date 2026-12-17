// Unified Artifact & Experiment Lineage Hub: single queryable workbench over
// `tachibana://artifact/*`, Harness playbook runs, and persisted 3D Observatory save slots,
// with live A/B structural diffing and 1-click cross-silo actions (Open in Observatory,
// Compare A/B, Fork in DAG, Export for Training, Inspect in Lab Result).

import { useCallback, useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { openExplore, setView } from "../actions/effects";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { QKEY } from "../bus/query";
import { CodeDiffView } from "../components/ui/CodeDiffView";
import { DataTable } from "../components/ui/DataTable";
import type { DataTableColumn } from "../components/ui/DataTable";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { UiBadge, UiButton, UiEmptyState } from "../components/ui/primitives";
import { explore, loadExternalFlowReport, loadFromSlot, pinCompare } from "../explore/store";
import type { FlowReport, SaveSlot } from "../explore/types";
import { OP, VIEW } from "../gen/ids";
import type { OpName } from "../gen/ops";
import type { WorkflowGraph } from "../lab/catalog";
import { replaceDeepLink } from "../shell/router";
import { openDagInTab } from "../store/drafts";
import { showResult } from "../store/lab";
import { patch, status, ui, useStore } from "../store/store";

interface ArtifactMeta {
  id: string;
  uri: string;
  kind: string;
  title: string;
  op: string;
  run_id?: string | null;
  created_utc: string;
  summary?: string | null;
}

interface ArtifactFull extends ArtifactMeta {
  data?: unknown;
}

interface HarnessRunSummary {
  run_id: string;
  name: string;
  state: string;
  owner: string;
  artifacts: string[];
}

export type ArtifactCategory = "all" | "traces" | "workflows" | "harness" | "scripts" | "slots" | "training";

export type CompareViewMode = "structural" | "side-by-side" | "unified";

export interface UnifiedArtifactRow {
  rowId: string;
  source: "server" | "slot";
  uri: string;
  title: string;
  kind: string;
  op: string;
  lineage: string;
  createdAt: string;
  summary: string;
  category: Exclude<ArtifactCategory, "all">;
  slotIndex?: number;
  slot?: SaveSlot;
}

export interface DiffEntry {
  path: string;
  kind: "added" | "removed" | "changed";
  a: unknown;
  b: unknown;
  delta?: number;
}

function classifyArtifact(kind: string, op: string): Exclude<ArtifactCategory, "all"> {
  const k = kind.toLowerCase();
  const o = op.toLowerCase();
  if (k.includes("slot")) return "slots";
  if (o.startsWith("trace_") || o.startsWith("steer_") || o.startsWith("neuron_") || o.startsWith("latent_") || k.includes("trace") || k.includes("flow")) {
    return "traces";
  }
  if (k.includes("workflow") || o.startsWith("workflow_")) return "workflows";
  if (k.includes("harness") || k.includes("playbook") || o.startsWith("harness_")) return "harness";
  if (k.includes("script") || k.includes("notebook") || o.startsWith("script_")) return "scripts";
  if (o.startsWith("flag") || o.startsWith("distill") || o.startsWith("corpus") || o.startsWith("rl_") || o.startsWith("eval") || o.startsWith("suite")) {
    return "training";
  }
  return "workflows";
}

function isFlowReport(val: unknown): val is FlowReport {
  if (!val || typeof val !== "object" || Array.isArray(val)) return false;
  const r = val as Record<string, unknown>;
  return Array.isArray(r.steps) && typeof r.model_id === "string" && typeof r.arch === "object";
}

function extractFlowReport(payload: unknown): FlowReport | null {
  if (isFlowReport(payload)) return payload;
  if (payload && typeof payload === "object" && !Array.isArray(payload)) {
    const rec = payload as Record<string, unknown>;
    if (isFlowReport(rec.report)) return rec.report;
    if (isFlowReport(rec.data)) return rec.data;
    if (rec.data && typeof rec.data === "object" && !Array.isArray(rec.data)) {
      const inner = rec.data as Record<string, unknown>;
      if (isFlowReport(inner.report)) return inner.report;
    }
  }
  return null;
}

function extractModelHint(payload: unknown): string | null {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return null;
  const rec = payload as Record<string, unknown>;
  for (const key of ["model_id", "model"]) {
    if (typeof rec[key] === "string" && rec[key]) return rec[key] as string;
  }
  if (rec.data && typeof rec.data === "object" && !Array.isArray(rec.data)) {
    return extractModelHint(rec.data);
  }
  return null;
}

function flattenLeaves(obj: unknown, prefix = "", out: Map<string, unknown> = new Map(), depth = 0): Map<string, unknown> {
  if (depth > 4 || out.size > 120) return out;
  if (obj === null || obj === undefined || typeof obj !== "object") {
    out.set(prefix || "$", obj);
    return out;
  }
  if (Array.isArray(obj)) {
    out.set(`${prefix || "$"}.length`, obj.length);
    for (let i = 0; i < Math.min(obj.length, 6); i++) {
      flattenLeaves(obj[i], `${prefix}[${i}]`, out, depth + 1);
    }
    return out;
  }
  const entries = Object.entries(obj as Record<string, unknown>);
  for (const [k, v] of entries.slice(0, 40)) {
    const next = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object") flattenLeaves(v, next, out, depth + 1);
    else out.set(next, v);
  }
  return out;
}

/** Structural + numeric delta diff between two artifact payloads. */
export function computeArtifactDiff(a: unknown, b: unknown): DiffEntry[] {
  const flatA = flattenLeaves(a);
  const flatB = flattenLeaves(b);
  const keys = Array.from(new Set([...flatA.keys(), ...flatB.keys()])).sort();
  const diffs: DiffEntry[] = [];
  for (const k of keys) {
    const hasA = flatA.has(k);
    const hasB = flatB.has(k);
    const va = flatA.get(k);
    const vb = flatB.get(k);
    if (hasA && !hasB) {
      diffs.push({ path: k, kind: "removed", a: va, b: undefined });
    } else if (!hasA && hasB) {
      diffs.push({ path: k, kind: "added", a: undefined, b: vb });
    } else if (JSON.stringify(va) !== JSON.stringify(vb)) {
      const delta = typeof va === "number" && typeof vb === "number" ? vb - va : undefined;
      diffs.push({ path: k, kind: "changed", a: va, b: vb, delta });
    }
  }
  return diffs;
}

function shortVal(v: unknown): string {
  if (v === undefined) return "—";
  if (v === null) return "null";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(4);
  if (typeof v === "string") return v.length > 72 ? `${v.slice(0, 72)}…` : v;
  const s = JSON.stringify(v);
  return s.length > 72 ? `${s.slice(0, 72)}…` : s;
}

function buildForkDag(row: UnifiedArtifactRow): WorkflowGraph {
  const safeId = row.rowId.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 20);
  if (row.source === "slot" && row.slot) {
    const sl = row.slot;
    return {
      id: `fork-${safeId}`,
      name: `Fork: ${sl.name}`,
      description: `Forked from Observatory Slot S${String((row.slotIndex ?? 0) + 1).padStart(2, "0")}.`,
      nodes: [
        {
          id: "in_slot",
          label: "Slot Config",
          kind: "input",
          arguments: { model: sl.model, prompt: sl.prompt, seed: sl.seed },
          position: { x: 48, y: 120 },
        },
        {
          id: "trace_1",
          label: "Trace Flow",
          kind: "op",
          op: OP.trace_flow,
          node: "local",
          arguments: { max_tokens: sl.maxTokens },
          position: { x: 360, y: 120 },
        },
        {
          id: "out_1",
          label: "Fork Artifact",
          kind: "output",
          arguments: { name: `${safeId}_fork` },
          position: { x: 680, y: 120 },
        },
      ],
      edges: [
        { id: "e1", from_node: "in_slot", from_path: "model", to_node: "trace_1", to_arg: "model" },
        { id: "e2", from_node: "in_slot", from_path: "prompt", to_node: "trace_1", to_arg: "prompt" },
        { id: "e3", from_node: "trace_1", from_path: "", to_node: "out_1", to_arg: "value" },
      ],
    };
  }
  return {
    id: `fork-${safeId}`,
    name: `Fork: ${row.title}`,
    description: `Downstream DAG forked from ${row.uri}.`,
    nodes: [
      {
        id: "art_in",
        label: "Load Artifact",
        kind: "op",
        op: OP.artifact_read,
        node: "local",
        arguments: { id: row.uri },
        position: { x: 48, y: 120 },
      },
      {
        id: "xform_1",
        label: "Extract Data",
        kind: "transform",
        arguments: { mode: "extract", path: "artifact.data" },
        position: { x: 360, y: 120 },
      },
      {
        id: "out_1",
        label: "Derived Artifact",
        kind: "output",
        arguments: { name: `${safeId}_derived` },
        position: { x: 680, y: 120 },
      },
    ],
    edges: [
      { id: "e1", from_node: "art_in", from_path: "", to_node: "xform_1", to_arg: "input" },
      { id: "e2", from_node: "xform_1", from_path: "", to_node: "out_1", to_arg: "value" },
    ],
  };
}

const CATEGORIES: { id: ArtifactCategory; label: string }[] = [
  { id: "all", label: "All" },
  { id: "traces", label: "Traces & Flows" },
  { id: "workflows", label: "Workflows" },
  { id: "harness", label: "Harness" },
  { id: "scripts", label: "Scripts" },
  { id: "slots", label: "Observatory Slots" },
  { id: "training", label: "Training / Eval" },
];

export function ArtifactsView() {
  const qc = useQueryClient();
  const exploreSlots = useStore(explore, (s) => s.slots);
  const [category, setCategory] = useState<ArtifactCategory>("all");
  const [selectedRow, setSelectedRow] = useState<UnifiedArtifactRow | null>(null);
  const [selectedPayload, setSelectedPayload] = useState<unknown>(null);
  const [pinA, setPinA] = useState<{ row: UnifiedArtifactRow; payload: unknown } | null>(null);
  const [pinB, setPinB] = useState<{ row: UnifiedArtifactRow; payload: unknown } | null>(null);
  const [showCompare, setShowCompare] = useState(false);
  const [compareMode, setCompareMode] = useState<CompareViewMode>("structural");

  const artifactsQ = useQuery({
    queryKey: QKEY.artifacts,
    queryFn: async () => {
      const ar = (await call(OP.artifacts_list, { limit: 200 })) as { artifacts?: ArtifactMeta[] };
      return ar.artifacts ?? [];
    },
  });

  const harnessQ = useQuery({
    queryKey: QKEY.harnessRuns,
    queryFn: async () => {
      const hr = (await call(OP.harness_list, {})) as { runs?: HarnessRunSummary[] };
      return hr.runs ?? [];
    },
  });

  const runById = useMemo(() => {
    const m = new Map<string, HarnessRunSummary>();
    for (const r of harnessQ.data ?? []) m.set(r.run_id, r);
    return m;
  }, [harnessQ.data]);

  const rows = useMemo<UnifiedArtifactRow[]>(() => {
    const serverRows: UnifiedArtifactRow[] = (artifactsQ.data ?? []).map((a) => {
      const parentRun = a.run_id ? runById.get(a.run_id) : undefined;
      const lineage = parentRun
        ? `${parentRun.name} (${parentRun.run_id})`
        : a.run_id
          ? a.run_id
          : a.op;
      return {
        rowId: a.id,
        source: "server",
        uri: a.uri,
        title: a.title || a.id,
        kind: a.kind,
        op: a.op,
        lineage,
        createdAt: a.created_utc,
        summary: a.summary || "",
        category: classifyArtifact(a.kind, a.op),
      };
    });

    const slotRows: UnifiedArtifactRow[] = [];
    exploreSlots.forEach((sl, idx) => {
      if (!sl) return;
      const code = `S${String(idx + 1).padStart(2, "0")}`;
      slotRows.push({
        rowId: `slot-${idx}`,
        source: "slot",
        uri: `local://observatory/slot/${code}`,
        title: `${code} · ${sl.name}`,
        kind: sl.report ? "observatory_slot (cached)" : "observatory_recipe",
        op: OP.trace_flow,
        lineage: `${sl.model} (${sl.quant})`,
        createdAt: sl.savedAt,
        summary: `${sl.summary.steps} steps · peak KL ${sl.summary.peakKl.toFixed(3)} · ${sl.interventions.length} edits`,
        category: "slots",
        slotIndex: idx,
        slot: sl,
      });
    });

    const merged = [...serverRows, ...slotRows];
    if (category === "all") return merged;
    return merged.filter((r) => r.category === category);
  }, [artifactsQ.data, exploreSlots, runById, category]);

  const readPayload = useCallback(async (row: UnifiedArtifactRow): Promise<unknown> => {
    if (row.source === "slot" && row.slot) {
      return row.slot.report ?? {
        slot: row.slot.slot,
        name: row.slot.name,
        model: row.slot.model,
        quant: row.slot.quant,
        prompt: row.slot.prompt,
        summary: row.slot.summary,
        interventions: row.slot.interventions,
        doses: row.slot.doses,
      };
    }
    const res = (await call(OP.artifact_read, { id: row.uri })) as unknown as { artifact: ArtifactFull };
    return res.artifact;
  }, []);

  const inspectMut = useMutation({
    mutationFn: async (row: UnifiedArtifactRow) => {
      const payload = await readPayload(row);
      return { row, payload };
    },
    onSuccess: ({ row, payload }) => {
      setSelectedRow(row);
      setSelectedPayload(payload);
    },
    onError: (e) => status(`Artifact inspect failed: ${errorText(e)}`, "error"),
  });

  const pinForCompare = useCallback(
    async (which: "A" | "B", row: UnifiedArtifactRow) => {
      try {
        const payload = selectedRow?.rowId === row.rowId && selectedPayload !== null ? selectedPayload : await readPayload(row);
        if (which === "A") setPinA({ row, payload });
        else setPinB({ row, payload });
        status(`Pinned ${row.title} to Compare ${which}.`);
      } catch (e) {
        status(`Pin failed: ${errorText(e)}`, "error");
      }
    },
    [readPayload, selectedPayload, selectedRow],
  );

  useEffect(() => {
    if (pinA && pinB) setShowCompare(true);
  }, [pinA, pinB]);

  const openInObservatory = (row: UnifiedArtifactRow, payload: unknown) => {
    if (row.source === "slot" && row.slotIndex !== undefined) {
      loadFromSlot(row.slotIndex, !row.slot?.report);
      openExplore();
      return;
    }
    const flow = extractFlowReport(payload);
    if (flow) {
      loadExternalFlowReport(flow, row.title);
      openExplore();
      return;
    }
    const modelHint = extractModelHint(payload);
    openExplore();
    if (modelHint) {
      replaceDeepLink("explore", { model: modelHint });
    }
    status(modelHint ? `Opened Observatory targeting ${modelHint}.` : "Opened 3D Observatory.");
  };

  const forkInDag = (row: UnifiedArtifactRow) => {
    const dag = buildForkDag(row);
    openDagInTab(dag, false);
    setView(VIEW.lab);
    replaceDeepLink(VIEW.lab, { tab: "compositor" });
    status(`Forked ${row.title} into a new Lab DAG tab.`);
  };

  const exportForTraining = (row: UnifiedArtifactRow, payload: unknown) => {
    const record = JSON.stringify({ uri: row.uri, title: row.title, op: row.op, lineage: row.lineage, payload });
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(record);
      status(`Copied training JSONL record for ${row.title}; opening flags_export.`);
    } else {
      status(`Prepared ${row.title} for training export.`);
    }
    setView(VIEW.lab);
    replaceDeepLink(VIEW.lab, { op: OP.flags_export });
    patch(ui, { lab: { n: (ui.get().lab?.n ?? 0) + 1, op: OP.flags_export, fill: {} } });
  };

  const inspectInLabResult = (row: UnifiedArtifactRow, payload: unknown) => {
    const raw =
      payload && typeof payload === "object" && !Array.isArray(payload) && "data" in (payload as Record<string, unknown>)
        ? (payload as Record<string, unknown>).data
        : payload;
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
      setView(VIEW.lab);
      replaceDeepLink(VIEW.lab, {});
      void showResult({
        kind: "result",
        op: (row.op || OP.artifact_read) as OpName,
        result: raw as Record<string, unknown>,
        arguments: {},
      });
      status(`Opened ${row.title} in Lab Result.`);
    } else {
      status("Selected artifact has no structured object payload for Lab Result.", "warn");
    }
  };

  const comparePayloads = useMemo(() => {
    if (!pinA || !pinB) return null;
    const unwrap = (payload: unknown) =>
      payload && typeof payload === "object" && !Array.isArray(payload) && "data" in (payload as Record<string, unknown>)
        ? (payload as Record<string, unknown>).data
        : payload;
    const a = unwrap(pinA.payload);
    const b = unwrap(pinB.payload);
    return {
      a,
      b,
      jsonA: JSON.stringify(a, null, 2) ?? "null",
      jsonB: JSON.stringify(b, null, 2) ?? "null",
    };
  }, [pinA, pinB]);

  const diffRows = useMemo(() => {
    if (!comparePayloads) return [];
    return computeArtifactDiff(comparePayloads.a, comparePayloads.b);
  }, [comparePayloads]);

  const inspectArtifact = inspectMut.mutate;
  const columns = useMemo<DataTableColumn<UnifiedArtifactRow>[]>(
    () => [
      {
        accessorKey: "title",
        header: "Artifact / Slot",
        cell: ({ row }) => (
          <button type="button" className="art-hub-link" onClick={() => inspectArtifact(row.original)}>
            <span className="cut">{row.original.title}</span>
          </button>
        ),
      },
      {
        accessorKey: "kind",
        header: "Kind",
        cell: ({ row }) => (
          <UiBadge tone={row.original.source === "slot" ? "accent" : "default"}>{row.original.kind}</UiBadge>
        ),
      },
      { accessorKey: "op", header: "Producer" },
      { accessorKey: "lineage", header: "Lineage" },
      {
        id: "actions",
        header: "Actions",
        enableSorting: false,
        cell: ({ row }) => (
          <div className="art-hub-row-acts">
            <UiButton size="sm" onClick={() => inspectArtifact(row.original)}>Inspect</UiButton>
            <UiButton size="sm" onClick={() => void pinForCompare("A", row.original)}>A</UiButton>
            <UiButton size="sm" onClick={() => void pinForCompare("B", row.original)}>B</UiButton>
            <UiButton size="sm" onClick={() => forkInDag(row.original)}>Fork DAG</UiButton>
          </div>
        ),
      },
    ],
    [inspectArtifact, pinForCompare],
  );

  const refreshAll = () => {
    void qc.invalidateQueries({ queryKey: QKEY.artifacts });
    void qc.invalidateQueries({ queryKey: QKEY.harnessRuns });
  };

  return (
    <div className="plat-view art-hub">
      <div className="plat-head">
        <div>
          <div className="plat-title">Artifacts &amp; Experiment Lineage</div>
          <div className="plat-sub">
            Unified hub across <code>tachibana://artifact/*</code>, Harness playbooks, workflow outputs, and IndexedDB 3D Observatory slots.
          </div>
        </div>
        <div className="plat-actions">
          {(pinA || pinB) && (
            <UiButton
              variant={showCompare ? "primary" : "default"}
              onClick={() => setShowCompare((v) => !v)}
            >
              {showCompare ? "Inspector View" : `Compare A/B (${pinA ? "A" : "—"}/${pinB ? "B" : "—"})`}
            </UiButton>
          )}
          <UiButton onClick={refreshAll}>
            {artifactsQ.isFetching || harnessQ.isFetching ? "Refreshing…" : "Refresh"}
          </UiButton>
        </div>
      </div>

      <div className="art-hub-filters" role="group" aria-label="Filter artifacts by category">
        {CATEGORIES.map((c) => (
          <UiButton
            key={c.id}
            size="sm"
            variant={category === c.id ? "primary" : "default"}
            active={category === c.id}
            aria-pressed={category === c.id}
            className="studio-chip"
            onClick={() => setCategory(c.id)}
          >
            {c.label}
          </UiButton>
        ))}
        <span className="plat-sub art-hub-count">
          {rows.length} item{rows.length === 1 ? "" : "s"}
        </span>
      </div>

      <ResizableSplit
        dockId="artifacts-hub"
        className="art-hub-split"
        defaultRight={420}
        minRight={300}
        maxRight={920}
        rightLabel="Artifact inspector"
        center={
          <div className="art-hub-table-pane">
            <DataTable
              data={rows}
              columns={columns}
              searchPlaceholder="Search by URI, title, op, or lineage…"
              ariaLabel="Unified artifacts table"
              emptyText="No artifacts captured yet. Run a DAG, Notebook, Harness playbook, or save a 3D Observatory slot."
              virtualized
              maxHeight={540}
              getRowId={(r) => r.rowId}
            />
          </div>
        }
        right={
          <div className="art-hub-inspector">
            {showCompare ? (
              <div className="art-hub-compare">
                <div className="plat-card-head">
                  <strong>Compare A / B</strong>
                  <div className="plat-actions">
                    {pinA?.row.source === "slot" && pinB?.row.source === "slot" && (
                      <UiButton
                        size="sm"
                        variant="primary"
                        onClick={() => {
                          pinCompare("A", pinA.row.slotIndex ?? null);
                          pinCompare("B", pinB.row.slotIndex ?? null);
                          openExplore();
                        }}
                      >
                        Open A/B in Observatory
                      </UiButton>
                    )}
                    <UiButton size="sm" onClick={() => { setPinA(null); setPinB(null); setShowCompare(false); }}>
                      Clear
                    </UiButton>
                  </div>
                </div>
                <div className="art-hub-ab-pins">
                  <UiBadge tone="accent">A: {pinA ? pinA.row.title : "unpinned"}</UiBadge>
                  <UiBadge tone="warn">B: {pinB ? pinB.row.title : "unpinned"}</UiBadge>
                </div>
                <div className="art-hub-diff-modes" role="group" aria-label="Compare diff view mode">
                  <UiButton
                    size="sm"
                    variant={compareMode === "structural" ? "primary" : "default"}
                    active={compareMode === "structural"}
                    aria-pressed={compareMode === "structural"}
                    onClick={() => setCompareMode("structural")}
                  >
                    Structural
                  </UiButton>
                  <UiButton
                    size="sm"
                    variant={compareMode === "side-by-side" ? "primary" : "default"}
                    active={compareMode === "side-by-side"}
                    aria-pressed={compareMode === "side-by-side"}
                    onClick={() => setCompareMode("side-by-side")}
                  >
                    Side-by-Side Diff
                  </UiButton>
                  <UiButton
                    size="sm"
                    variant={compareMode === "unified" ? "primary" : "default"}
                    active={compareMode === "unified"}
                    aria-pressed={compareMode === "unified"}
                    onClick={() => setCompareMode("unified")}
                  >
                    Unified Diff
                  </UiButton>
                </div>
                {!pinA || !pinB || !comparePayloads ? (
                  <UiEmptyState
                    title="Pin two artifacts to diff"
                    description="Click A and B on any two rows in the table to compare metrics, outputs, or recipes side by side."
                  />
                ) : compareMode === "structural" ? (
                  diffRows.length === 0 ? (
                    <UiEmptyState title="Payloads match" description="No structural differences detected across inspected fields." />
                  ) : (
                    <div className="art-hub-diff-list">
                      {diffRows.map((d) => (
                        <div key={d.path} className={`art-hub-diff-row ${d.kind}`}>
                          <span className="mono cut">{d.path}</span>
                          <span className="mono cut">{shortVal(d.a)}</span>
                          <span className="mono cut">
                            {shortVal(d.b)}
                            {d.delta !== undefined ? ` (${d.delta >= 0 ? "+" : ""}${d.delta.toFixed(4)})` : ""}
                          </span>
                        </div>
                      ))}
                    </div>
                  )
                ) : (
                  <CodeDiffView
                    original={comparePayloads.jsonA}
                    modified={comparePayloads.jsonB}
                    mode={compareMode}
                    originalLabel={`A: ${pinA.row.title}`}
                    modifiedLabel={`B: ${pinB.row.title}`}
                    language="json"
                    ariaLabel="Artifact A/B JSON diff"
                  />
                )}
              </div>
            ) : !selectedRow ? (
              <UiEmptyState
                title="Select an artifact"
                description="Inspect any server artifact or saved Observatory slot to jump across Observatory, Lab DAGs, A/B Diff, or Training Export."
              />
            ) : (
              <div className="art-hub-detail">
                <div className="plat-card-head">
                  <strong className="cut">{selectedRow.title}</strong>
                  <UiBadge tone={selectedRow.source === "slot" ? "accent" : "good"}>{selectedRow.kind}</UiBadge>
                </div>
                <div className="plat-sub mono cut">{selectedRow.uri}</div>
                <div className="art-hub-meta-row">
                  <UiBadge>op: {selectedRow.op}</UiBadge>
                  <UiBadge>lineage: {selectedRow.lineage}</UiBadge>
                </div>
                {selectedRow.summary ? <div className="plat-sub">{selectedRow.summary}</div> : null}

                <div className="art-hub-actions">
                  <UiButton size="sm" variant="primary" onClick={() => openInObservatory(selectedRow, selectedPayload)}>
                    Open in Observatory
                  </UiButton>
                  <UiButton size="sm" onClick={() => void pinForCompare(pinA ? "B" : "A", selectedRow)}>
                    Compare A/B
                  </UiButton>
                  <UiButton size="sm" onClick={() => forkInDag(selectedRow)}>
                    Fork in DAG
                  </UiButton>
                  <UiButton size="sm" onClick={() => exportForTraining(selectedRow, selectedPayload)}>
                    Export for Training
                  </UiButton>
                  <UiButton size="sm" onClick={() => inspectInLabResult(selectedRow, selectedPayload)}>
                    Lab Result
                  </UiButton>
                </div>

                <pre className="plat-pre art-hub-pre">{JSON.stringify(selectedPayload, null, 2)}</pre>
              </div>
            )}
          </div>
        }
      />
    </div>
  );
}
