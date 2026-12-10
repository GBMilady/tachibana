import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { call } from "../bus/client";
import type * as Client from "../bus/client";
import { dispatch, dispatchGap } from "../bus/events";
import evalJson from "../fixtures/eval_job.json";
import { OP } from "../gen/ids";
import type { JobStatus } from "../types/common";
import type { EvalStatus } from "../types/eval";
import type { BusEvent } from "../types/events";
import { applyEvalEvent, evalRun, followEval, fraction, isLive, mirrorOfStatus, NO_EVAL, resetEval, restoreEval, startEval, stopEval, syncEval } from "./evalRun";
import { jobs } from "./jobs";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn() }));

type Recording = Omit<BusEvent, "seq" | "at_ms">[];
const rec = evalJson as unknown as { queued: JobStatus; events: Recording; status: EvalStatus };
const id = rec.queued.job_id;
let seq = 0;
const event = (e: Recording[number]): BusEvent => ({ ...structuredClone(e), seq: ++seq, at_ms: seq }) as BusEvent;

/** What the fake server answers, by operation. */
function serve(answers: Partial<Record<string, (args: Record<string, unknown>) => unknown>>): { calls: { op: string; args: Record<string, unknown> }[] } {
  const made: { op: string; args: Record<string, unknown> }[] = [];
  vi.mocked(call).mockImplementation((async (op: string, args: Record<string, unknown>) => {
    made.push({ op, args });
    const answer = answers[op];
    if (!answer) throw new Error(`unexpected call of ${op}`);
    return answer(args);
  }) as never);
  return { calls: made };
}

let stop: () => void = () => undefined;

beforeEach(() => {
  sessionStorage.clear();
  resetEval();
  jobs.set([]);
  stop = followEval();
});

afterEach(() => stop());

describe("the eval mirror", () => {
  it("fed the recorded stream of an eval job ends in the state job_status shows", () => {
    let m = mirrorOfStatus(rec.queued as unknown as EvalStatus);
    expect(m).toEqual({ ...NO_EVAL, jobId: id, phase: "queued" });
    const seen: number[] = [];
    for (const e of rec.events) {
      m = applyEvalEvent(m, event(e));
      seen.push(m.rows.length);
    }
    const truth = mirrorOfStatus(rec.status);
    // the rows arrived one by one, in run order
    expect([...new Set(seen)]).toEqual([0, 1, 2]);
    expect(m.phase).toBe("done");
    expect(m.rows).toEqual(rec.status.result?.report.results);
    expect(m.progress).toEqual(rec.status.progress);
    expect(fraction(m)).toBe(1);
    // what is not an event comes with the result: the best row and where the report is
    expect({ ...m, best: truth.best, report: truth.report }).toEqual(truth);
    expect(truth.best).toBe(rec.status.result?.best.n64_ce);
    expect(truth.report?.md).toBe(rec.status.result?.artifacts.md);
  });

  it("leaves the mirror alone for events of another job, and before any job", () => {
    const other = { ...event(rec.events.find((e) => e.kind === "partial")!), topic: "job:eval-other" };
    const m = mirrorOfStatus(rec.queued as unknown as EvalStatus);
    expect(applyEvalEvent(m, other)).toBe(m);
    expect(applyEvalEvent(NO_EVAL, event(rec.events[0]!))).toBe(NO_EVAL);
  });

  it("shows the model that is being loaded, what a queued job waits for, and why a job failed", () => {
    let m = mirrorOfStatus(rec.queued as unknown as EvalStatus);
    m = applyEvalEvent(m, event({ topic: `job:${id}`, kind: "state", data: { state: "queued", waiting_on: "memory" } }));
    expect([m.phase, m.waiting, isLive(m)]).toEqual(["queued", "memory", true]);
    m = applyEvalEvent(m, event({ topic: `job:${id}`, kind: "state", data: { state: "running" } }));
    m = applyEvalEvent(m, event({ topic: `job:${id}`, kind: "loading", data: { model_id: "tiny-dense" } }));
    expect([m.waiting, m.loading]).toEqual(["", "tiny-dense"]);
    m = applyEvalEvent(m, event({ topic: `job:${id}`, kind: "progress", data: { done: 1, total: 4, label: "tiny-dense" } }));
    expect([m.loading, fraction(m)]).toEqual(["", 0.25]);
    m = applyEvalEvent(m, event({ topic: `job:${id}`, kind: "state", data: { state: "failed", error: "it broke" } }));
    expect([m.phase, m.error, isLive(m)]).toEqual(["failed", "it broke", false]);
  });

  it("takes the rows of a job that still runs from its status, and its refusal", () => {
    const rows = rec.status.result!.report.results;
    const running = { ...rec.queued, state: "running", partial: rows.slice(0, 1), progress: { done: 81, total: 162, label: "x" } } as unknown as EvalStatus;
    const m = mirrorOfStatus(running);
    expect([m.phase, m.rows.length, m.best, m.report]).toEqual(["running", 1, null, null]);
    const refused = mirrorOfStatus({ ...rec.queued, state: "failed", error: "resource_refused: no room", resource_refused: { needed_bytes: 5 } } as unknown as EvalStatus);
    expect(refused.refused).toEqual({ needed_bytes: 5 });
  });

  it("starts the job, follows its events, and reads its status when the stream says it ended", async () => {
    const server = serve({ [OP.eval]: () => rec.queued, [OP.job_status]: () => rec.status, [OP.job_cancel]: () => rec.queued });
    await startEval({ out_dir: "out" });
    expect(server.calls[0]).toEqual({ op: OP.eval, args: { out_dir: "out" } });
    expect(evalRun.get().jobId).toBe(id);
    // the job is in the list the Lab shows
    expect(jobs.get().map((j) => j.job_id)).toEqual([id]);
    for (const e of rec.events) dispatch(event(e));
    await vi.waitFor(() => expect(evalRun.get()).toEqual(mirrorOfStatus(rec.status)));
    // the status was read twice: once right after the start (a short job can end before
    // its call answers), once when the stream said the job ended
    expect(server.calls.filter((c) => c.op === OP.job_status)).toEqual([{ op: OP.job_status, args: { job_id: id } }, { op: OP.job_status, args: { job_id: id } }]);
    // a job that ended is not cancelled again
    await stopEval();
    expect(server.calls.some((c) => c.op === OP.job_cancel)).toBe(false);
  });

  it("cancels a job that runs, and reads the state again after a gap", async () => {
    const running = { ...rec.queued, state: "running" } as JobStatus;
    const held = { status: running as unknown as EvalStatus };
    const server = serve({ [OP.eval]: () => running, [OP.job_status]: () => held.status, [OP.job_cancel]: () => running });
    await startEval({ out_dir: "out" });
    await stopEval();
    expect(server.calls.at(-1)).toEqual({ op: OP.job_cancel, args: { job_id: id } });
    // events were lost: the status is the truth
    held.status = { ...running, state: "cancelled", partial: rec.status.result!.report.results.slice(0, 1) } as unknown as EvalStatus;
    dispatchGap();
    await vi.waitFor(() => expect(evalRun.get().phase).toBe("cancelled"));
    expect(evalRun.get().rows.length).toBe(1);
  });

  it("finds its job again after a reload, and forgets a job the server does not have", async () => {
    const server = serve({ [OP.eval]: () => rec.queued, [OP.job_status]: () => rec.status });
    await startEval({ out_dir: "out" });
    resetEval();
    await restoreEval();
    expect(evalRun.get()).toEqual(mirrorOfStatus(rec.status));
    expect(server.calls.at(-1)).toEqual({ op: OP.job_status, args: { job_id: id } });
    resetEval();
    const gone = serve({
      [OP.job_status]: () => {
        throw new Error("no job in this process");
      },
    });
    await restoreEval();
    expect(evalRun.get()).toEqual(NO_EVAL);
    // the id is forgotten: the next visit asks for nothing
    await restoreEval();
    await syncEval();
    expect(gone.calls.length).toBe(1);
  });
});
