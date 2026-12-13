// Every recorded answer and event of the run operations, checked against the type the
// page reads it through. This file has no run-time content: `tsc --noEmit` is the test.

import prompts from "../fixtures/prompts.json";
import run from "../fixtures/run.json";
import runArena from "../fixtures/run_arena.json";
import runPlan from "../fixtures/run_plan.json";
import runStateNone from "../fixtures/run_state_none.json";
import type { Envelope, Widen } from "./common";
import type { BusEvent, RunDone, RunPrimed, RunStateEvent, RunToken } from "./events";
import type { Prompts, RunFlagResult, RunList, RunPlan, RunStart, RunState } from "./run";

/** A recorded event: the stream's own numbering and time are scrubbed from a recording. */
type Recorded<D> = Widen<Omit<BusEvent<D>, "seq" | "at_ms">>;

run.start satisfies Widen<RunStart>;
run.state satisfies Widen<RunState>;
run.flag satisfies Widen<RunFlagResult>;
run.closed satisfies Widen<Envelope & { run_id: string; closed: boolean }>;
run.events satisfies Recorded<Partial<RunPrimed & RunToken & RunDone & RunStateEvent>>[];
runArena.start satisfies Widen<RunStart>;
runArena.state satisfies Widen<RunState>;
runArena.events satisfies Recorded<Partial<RunPrimed & RunToken & RunDone & RunStateEvent>>[];
runPlan satisfies Widen<RunPlan>;
runStateNone satisfies Widen<RunList>;
prompts satisfies Widen<Prompts>;
