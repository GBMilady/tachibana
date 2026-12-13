// What the Eval view reads: the rows of the `eval` job (each a scored model in one
// variant, as the job's `partial` events and its report carry them), and the job's status.
// Checked against the recording of an eval job in `types/table.check.ts`.

import type { Envelope, JobStatus } from "./common";

/** The score of one prompt of the suite. */
export interface PromptScore {
  id: string;
  ce: number;
  ppl: number;
  tokens_scored: number;
  windows: number;
}

/** One row of the eval table: a model scored in one variant. The table's columns are the
    fields `describe` names (`columns.eval[].id`). */
export interface EvalRow {
  model_id: string;
  display_name: string;
  family: string;
  /** The variant in words: `FP32`, `N64-QAT`, `N64-QAT k=2`. */
  variant: string;
  quant: string;
  top_k: number | null;
  ce: number;
  ppl: number;
  val_ce: number | null;
  relu2_active_pct: number | null;
  relu2_active_pct_by_layer: (number | null)[] | null;
  block_active_pct: number | null;
  n64_tps: number | null;
  rdram_mb: number | null;
  /** Measured on this machine (left out of a recording: it differs between runs). */
  mac_tps?: number | null;
  seconds?: number | null;
  params: number;
  tokens_scored: number;
  prompts: PromptScore[];
  /** A MoE: how often each expert was picked. */
  expert_load: number[] | null;
  expert_share_min: number | null;
  expert_share_max: number | null;
}

/** The result of the `eval` job. */
export interface EvalResult extends Envelope {
  job_id: string;
  /** The index of the row with the lowest cross-entropy on the N64, when there is one. */
  best: { n64_ce?: number | null };
  /** Where the report was written. */
  artifacts: { dir: string; json: string; md: string; status?: string };
  report: { results: EvalRow[]; prompts: { id: string; category: string; mode: string; source: string; tokens: number }[] };
}

/** `job_status` of an eval job: the rows it has so far while it runs, its result when done. */
export interface EvalStatus extends Omit<JobStatus, "result"> {
  partial?: EvalRow[];
  result?: EvalResult;
  waiting_on?: string;
  /** The memory guard's numbers, when it refused the job. */
  resource_refused?: unknown;
}

declare module "./common" {
  interface OpResults {
    eval: JobStatus;
  }
}
