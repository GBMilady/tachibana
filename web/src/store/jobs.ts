// The jobs of the server, as `jobs` lists them, kept current by the `job:` topics: a job
// op answers with its `job_status` at once, and its state, progress and rows follow as
// events. The Lab draws the list; the shell counts it for the Lab's tab.

import { call } from "../bus/client";
import { listen, listenGap } from "../bus/events";
import { OP } from "../gen/ids";
import type { JobStatus } from "../types/common";
import { TOPIC, topicId } from "../types/events";
import type { BusEvent, JobStateEvent, Progress } from "../types/events";
import { createStore } from "./store";

export const jobs = createStore<JobStatus[]>([]);

export async function loadJobs(): Promise<void> {
  jobs.set((await call(OP.jobs, {})).jobs);
}

/** A job the page started: its first status joins the list at once. */
export function addJob(job: JobStatus): void {
  jobs.set((last) => (last.some((j) => j.job_id === job.job_id) ? last.map((j) => (j.job_id === job.job_id ? job : j)) : [...last, job]));
}

export function isLive(job: JobStatus): boolean {
  return job.state === "queued" || job.state === "running";
}

/** One event of a `job:<id>` topic applied to the list. Null: the job is not in the list
    (another window started it), so the list is read again. */
export function applyJobEvent(last: JobStatus[], event: BusEvent): JobStatus[] | null {
  const id = topicId(event.topic);
  if (!last.some((j) => j.job_id === id)) return null;
  if (event.kind === "state") {
    const d = event.data as unknown as JobStateEvent;
    return last.map((j) => (j.job_id === id ? { ...j, state: d.state, ...(d.error ? { error: d.error } : {}) } : j));
  }
  if (event.kind === "progress") {
    const d = event.data as unknown as Progress;
    return last.map((j) => (j.job_id === id ? { ...j, progress: { done: d.done, total: d.total, label: d.label } } : j));
  }
  return last;
}

/** The Lab's tab line: `no jobs`, `1 job`, `2 jobs, 1 running`. */
export function jobsLine(list: JobStatus[]): string {
  if (!list.length) return "no jobs";
  const live = list.filter(isLive).length;
  const count = `${list.length} job${list.length === 1 ? "" : "s"}`;
  return live ? `${count}, ${live} running` : count;
}

export function followJobs(): () => void {
  // One read of the list at a time: a job another window started announces itself with a
  // burst of events, and each would otherwise be a call. What arrives while the list is
  // being read is not applied to the old list, so the list is read once more after.
  let reading = false;
  let again = false;
  const reload = () => {
    if (reading) {
      again = true;
      return;
    }
    reading = true;
    void loadJobs()
      .catch(() => undefined)
      .finally(() => {
        reading = false;
        if (again) {
          again = false;
          reload();
        }
      });
  };
  const stops = [
    listen(TOPIC.job, (event) => {
      const next = reading ? null : applyJobEvent(jobs.get(), event);
      if (next === null) reload();
      else jobs.set(next);
    }),
    listenGap(reload),
  ];
  return () => stops.forEach((stop) => stop());
}
