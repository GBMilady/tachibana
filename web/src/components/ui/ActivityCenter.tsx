// Studio Bar Global Activity, Live Jobs, Harness Approval Gates & Notification Center.
// Uses Radix DropdownMenu with `modal={false}` (strict zero-CSP-violation policy) so
// operators can approve/reject agent harness gates or cancel jobs from any view.

import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bell, Check, ShieldAlert, Square, Trash2, X } from "lucide-react";
import { openWebTab } from "../../actions/effects";
import { call } from "../../bus/client";
import { errorText } from "../../bus/errors";
import { QKEY } from "../../bus/query";
import { OP } from "../../gen/ids";
import { isLive, jobs } from "../../store/jobs";
import { clearNotificationHistory, notifications } from "../../store/notifications";
import { status, useStore } from "../../store/store";

interface HarnessGateRun {
  run_id: string;
  name: string;
  state: string;
  steps_done: number;
  steps_total: number;
  pending_approval?: {
    step_id: string;
    op: string;
    node: string;
    reason: string;
  } | null;
}

export function ActivityCenter() {
  const qc = useQueryClient();
  const jobList = useStore(jobs);
  const history = useStore(notifications, (n) => n.history);

  const liveJobs = jobList.filter(isLive);

  const runsQ = useQuery({
    queryKey: QKEY.harnessRuns,
    queryFn: async () => {
      try {
        const res = (await call(OP.harness_list, {})) as { runs?: HarnessGateRun[] };
        return res.runs ?? [];
      } catch {
        return [] as HarnessGateRun[];
      }
    },
    staleTime: 10_000,
    retry: false,
  });

  const pendingGates = (runsQ.data ?? []).filter((r) => r.state === "waiting_approval" && r.pending_approval);
  const badgeCount = pendingGates.length + liveJobs.length;
  const hasAlert = pendingGates.length > 0;

  const gateMut = useMutation({
    mutationFn: async ({ runId, action }: { runId: string; action: "approve" | "reject" }) => {
      await call(OP.harness_control, { run_id: runId, action });
      return { runId, action };
    },
    onSuccess: ({ runId, action }) => {
      void qc.invalidateQueries({ queryKey: QKEY.harnessRuns });
      status(`Harness ${runId}: ${action}`);
    },
    onError: (e) => status(`Approval action failed: ${errorText(e)}`, "error"),
  });

  const cancelJob = (jobId: string) => {
    void call(OP.job_cancel, { job_id: jobId }).catch((e) => status(`Cancel failed: ${errorText(e)}`, "error"));
  };

  return (
    <DropdownMenu.Root modal={false}>
      <DropdownMenu.Trigger asChild>
        <button
          type="button"
          className={`studio-icon-btn activity-btn${hasAlert ? " has-alert" : ""}`}
          aria-label={
            badgeCount > 0
              ? `Activity and approvals (${pendingGates.length} approvals, ${liveJobs.length} running jobs)`
              : "Activity and approvals"
          }
          title={
            hasAlert
              ? `${pendingGates.length} agent approval gate(s) waiting`
              : liveJobs.length > 0
                ? `${liveJobs.length} background job(s) running`
                : "Activity, jobs & approval gates"
          }
        >
          {hasAlert ? <ShieldAlert size={14} aria-hidden="true" /> : <Bell size={14} aria-hidden="true" />}
          {badgeCount > 0 ? <span className={`activity-badge mono${hasAlert ? " warn" : ""}`}>{badgeCount}</span> : null}
        </button>
      </DropdownMenu.Trigger>

      <DropdownMenu.Portal>
        <DropdownMenu.Content className="rx-menu activity-menu" sideOffset={6} align="end">
          <div className="activity-head">
            <span className="rx-menu-label">Activity &amp; Approvals</span>
            <button
              type="button"
              className="activity-link"
              onClick={() => openWebTab("harness")}
            >
              Open Harness →
            </button>
          </div>

          {pendingGates.length > 0 ? (
            <div className="activity-section">
              <div className="rx-menu-label">Approval Gates ({pendingGates.length})</div>
              {pendingGates.map((r) => (
                <div key={r.run_id} className="activity-gate-card">
                  <div className="activity-gate-title">
                    <strong>{r.name}</strong>
                    <span className="mono">{r.pending_approval?.op}</span>
                  </div>
                  <div className="activity-gate-sub">{r.pending_approval?.reason}</div>
                  <div className="activity-gate-actions">
                    <button
                      type="button"
                      className="plat-btn good"
                      disabled={gateMut.isPending}
                      onClick={() => gateMut.mutate({ runId: r.run_id, action: "approve" })}
                    >
                      <Check size={11} aria-hidden="true" /> Approve
                    </button>
                    <button
                      type="button"
                      className="plat-btn danger"
                      disabled={gateMut.isPending}
                      onClick={() => gateMut.mutate({ runId: r.run_id, action: "reject" })}
                    >
                      <X size={11} aria-hidden="true" /> Reject
                    </button>
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          <div className="activity-section">
            <div className="rx-menu-label">Running Jobs ({liveJobs.length})</div>
            {liveJobs.length === 0 ? (
              <div className="activity-empty">No active background jobs.</div>
            ) : (
              liveJobs.map((j) => (
                <div key={j.job_id} className="activity-job-row">
                  <div className="activity-job-meta">
                    <span className="mono cut">{j.op}</span>
                    <span className="activity-sub mono">{j.state}</span>
                  </div>
                  <button
                    type="button"
                    className="activity-mini-btn"
                    title={`Cancel ${j.op}`}
                    aria-label={`Cancel job ${j.job_id}`}
                    onClick={() => cancelJob(j.job_id)}
                  >
                    <Square size={10} aria-hidden="true" />
                  </button>
                </div>
              ))
            )}
          </div>

          <DropdownMenu.Separator className="rx-menu-sep" />

          <div className="activity-section">
            <div className="activity-head">
              <span className="rx-menu-label">Recent Notices ({history.length})</span>
              {history.length > 0 ? (
                <button
                  type="button"
                  className="activity-link"
                  aria-label="Clear notification history"
                  onClick={clearNotificationHistory}
                >
                  <Trash2 size={11} aria-hidden="true" /> Clear
                </button>
              ) : null}
            </div>
            {history.length === 0 ? (
              <div className="activity-empty">No recent notices.</div>
            ) : (
              <div className="activity-log">
                {history.slice(0, 8).map((n) => (
                  <div key={n.id} className={`activity-notice${n.kind ? ` ${n.kind}` : ""}`}>
                    <span className="cut">{n.text}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}
