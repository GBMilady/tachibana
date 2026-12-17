// Cron, Interval, and One-Shot Timer Scheduler panel for Lab Workflows & TachibanaScripts.

import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { QKEY } from "../bus/query";
import { CodeEditor } from "../components/ui/CodeEditor";
import { UiRadixSelect, UiSwitch } from "../components/ui/primitives";
import type { UiSelectOption } from "../components/ui/primitives";
import { OP } from "../gen/ids";
import { status } from "../store/store";
import type { WorkflowGraph } from "./Compositor";

const TARGET_KIND_OPTIONS: readonly UiSelectOption[] = [
  { value: "workflow", label: "Visual DAG Workflow" },
  { value: "script", label: "TachibanaScript" },
];

const TRIGGER_MODE_OPTIONS: readonly UiSelectOption[] = [
  { value: "every_s", label: "Interval (seconds)" },
  { value: "delay_s", label: "One-shot Timer (seconds)" },
  { value: "cron", label: "Cron (5-field UTC)" },
];

interface ScheduleItem {
  id: string;
  name: string;
  enabled: boolean;
  trigger: { type: string; every_s?: number; run_at_utc?: string; expr?: string };
  target: { kind: string; id?: string; op?: string };
  owner: string;
  next_run_utc?: string | null;
  last_run_utc?: string | null;
  last_status?: string | null;
  last_error?: string | null;
  run_count: number;
}

export interface ScheduleDraft {
  name: string;
  kind: "workflow" | "script";
  workflow?: WorkflowGraph;
  scriptSource?: string;
}

export function SchedulesPanel({
  draft,
  onClearDraft,
}: {
  draft: ScheduleDraft | null;
  onClearDraft: () => void;
}) {
  const qc = useQueryClient();
  const [name, setName] = useState(draft?.name ?? "Scheduled Lab Run");
  const [triggerMode, setTriggerMode] = useState<"every_s" | "delay_s" | "cron">("every_s");
  const [everyS, setEveryS] = useState("300");
  const [delayS, setDelayS] = useState("60");
  const [cronExpr, setCronExpr] = useState("*/15 * * * *");
  const [kind, setKind] = useState<"workflow" | "script">(draft?.kind ?? "script");
  const [startEnabled, setStartEnabled] = useState(true);
  const [workflowId, setWorkflowId] = useState(draft?.workflow?.id ?? "tpl-circuit-observatory");
  const [scriptSource, setScriptSource] = useState(draft?.scriptSource ?? "let t = @tokenize(text: \"Hello, world.\", bos: true)\nemit(len(t.ids))");

  useEffect(() => {
    if (draft) {
      setName(draft.name);
      setKind(draft.kind);
      if (draft.workflow) setWorkflowId(draft.workflow.id);
      if (draft.scriptSource) setScriptSource(draft.scriptSource);
    }
  }, [draft]);

  const schedulesQ = useQuery({
    queryKey: QKEY.schedules,
    queryFn: async () => {
      const res = (await call(OP.schedule_list, {})) as { schedules?: ScheduleItem[] };
      return res.schedules ?? [];
    },
  });

  const items = schedulesQ.data ?? [];

  async function refresh(): Promise<void> {
    await qc.invalidateQueries({ queryKey: QKEY.schedules });
  }

  const createMut = useMutation({
    mutationFn: async () => {
      const target =
        kind === "workflow"
          ? draft?.workflow
            ? { kind: "workflow", graph: draft.workflow }
            : { kind: "workflow", id: workflowId }
          : { kind: "script", source: scriptSource };
      const args: Record<string, unknown> = { name: name.trim() || "Lab Timer", target, enabled: startEnabled };
      if (triggerMode === "every_s") args.every_s = Math.max(5, Number(everyS) || 60);
      else if (triggerMode === "delay_s") args.delay_s = Math.max(1, Number(delayS) || 30);
      else args.cron = cronExpr.trim();
      await call(OP.schedule_create, args as never);
    },
    onSuccess: () => {
      onClearDraft();
      void qc.invalidateQueries({ queryKey: QKEY.schedules });
      status(`Created schedule "${name}"`);
    },
    onError: (e) => status(`Create schedule failed: ${errorText(e)}`, "error"),
  });

  const actMut = useMutation({
    mutationFn: async ({ id, action }: { id: string; action: "enable" | "disable" | "run_now" | "delete" }) => {
      await call(OP.schedule_control, { id, action });
      return { id, action };
    },
    onSuccess: ({ id, action }) => {
      void qc.invalidateQueries({ queryKey: QKEY.schedules });
      status(`Schedule ${id}: ${action}`);
    },
    onError: (e, varsIn) => status(`Schedule ${varsIn.action} failed: ${errorText(e)}`, "error"),
  });

  async function createSchedule(): Promise<void> {
    createMut.mutate();
  }

  async function act(id: string, action: "enable" | "disable" | "run_now" | "delete"): Promise<void> {
    actMut.mutate({ id, action });
  }

  return (
    <div className="plat-view">
      <div className="plat-head">
        <div>
          <div className="plat-title">Schedules</div>
          <div className="plat-sub">Run a workflow or script on an interval, a 5-field cron, or once after a delay.</div>
        </div>
        <button type="button" className="plat-btn" onClick={() => void refresh()}>Refresh</button>
      </div>

      <div className="plat-card">
        <div className="plat-title">New Timer / Cron Schedule</div>
        <div className="plat-form-row">
          <label className="login-field">
            <span>Name</span>
            <input className="plat-input" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <div className="login-field">
            <label htmlFor="sched-target-kind">Target Type</label>
            <UiRadixSelect
              id="sched-target-kind"
              ariaLabel="Target Type"
              value={kind}
              onValueChange={(v) => setKind(v as "workflow" | "script")}
              options={TARGET_KIND_OPTIONS}
            />
          </div>
          <div className="login-field">
            <label htmlFor="sched-trigger-mode">Trigger</label>
            <UiRadixSelect
              id="sched-trigger-mode"
              ariaLabel="Trigger"
              value={triggerMode}
              onValueChange={(v) => setTriggerMode(v as "every_s" | "delay_s" | "cron")}
              options={TRIGGER_MODE_OPTIONS}
            />
          </div>
          {triggerMode === "every_s" && (
            <label className="login-field">
              <span>Every (s, min 5)</span>
              <input className="plat-input" type="number" min={5} value={everyS} onChange={(e) => setEveryS(e.target.value)} />
            </label>
          )}
          {triggerMode === "delay_s" && (
            <label className="login-field">
              <span>Run after (s)</span>
              <input className="plat-input" type="number" min={1} value={delayS} onChange={(e) => setDelayS(e.target.value)} />
            </label>
          )}
          {triggerMode === "cron" && (
            <label className="login-field">
              <span>Cron (`min hr dom mon dow`)</span>
              <input className="plat-input" value={cronExpr} onChange={(e) => setCronExpr(e.target.value)} />
            </label>
          )}
          <UiSwitch
            checked={startEnabled}
            onCheckedChange={setStartEnabled}
            label="Enabled"
            className="plat-check"
          />
          <button type="button" className="plat-btn primary" onClick={() => void createSchedule()}>
            Create Schedule
          </button>
        </div>

        {kind === "workflow" ? (
          draft?.workflow ? (
            <div className="plat-sub">Attached inline DAG workflow: <strong>{draft.workflow.name}</strong> ({draft.workflow.nodes.length} nodes)</div>
          ) : (
            <label className="login-field">
              <span>Workflow ID</span>
              <input className="plat-input" value={workflowId} onChange={(e) => setWorkflowId(e.target.value)} />
            </label>
          )
        ) : (
          <div className="login-field">
            <span>TachibanaScript Source</span>
            <CodeEditor language="tachibanascript" ariaLabel="Scheduled TachibanaScript source" minRows={4} value={scriptSource} onChange={(next) => setScriptSource(next)} />
          </div>
        )}
      </div>

      <div className="plat-card">
        <div className="plat-title">Active &amp; Saved Schedules ({items.length})</div>
        <table className="plat-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Name</th>
              <th>Target</th>
              <th>Trigger</th>
              <th>Next Run (UTC)</th>
              <th>Runs / Last</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {items.map((s) => (
              <tr key={s.id}>
                <td>{s.id}</td>
                <td>{s.name}</td>
                <td>{s.target.kind}</td>
                <td>{s.trigger.type === "interval" ? `every ${s.trigger.every_s}s` : s.trigger.type === "cron" ? s.trigger.expr : `once @ ${s.trigger.run_at_utc}`}</td>
                <td>{s.enabled ? (s.next_run_utc ?? "—") : "paused"}</td>
                <td>
                  {s.run_count} · <span className={`plat-badge ${s.last_status ?? ""}`}>{s.last_status ?? "never"}</span>
                </td>
                <td>
                  <div className="plat-actions">
                    <button type="button" className="plat-btn" onClick={() => void act(s.id, "run_now")}>Run Now</button>
                    <span className="plat-switch-cell">
                      <UiSwitch
                        checked={s.enabled}
                        onCheckedChange={(next) => void act(s.id, next ? "enable" : "disable")}
                        label={s.enabled ? "On" : "Paused"}
                        ariaLabel={`${s.enabled ? "Pause" : "Resume"} ${s.name}`}
                      />
                    </span>
                    <button type="button" className="plat-btn danger" onClick={() => void act(s.id, "delete")}>Delete</button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
