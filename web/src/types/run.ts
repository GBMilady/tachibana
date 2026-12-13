// What the page reads of the run operations (`run_plan`, `run_start`, `run_retune`,
// `run_stop`, `run_state`, `run_flag`, `run_close`, `prompts`). Written by hand and held
// against the recorded answers in `run.check.ts`: a field read here that the core does not
// send is a type error. A figure that measures time (`mac_tps`, `ms`, `seconds`) is
// optional: the recordings are scrubbed of them, and a run that has shown nothing has none.

import type { Envelope } from "./common";
import type { PieceOfPrefix } from "./events";

/** What a side runs as: the precision, the MoE top-k where there is one, and the words
    the core prints for the two (`N64-QAT k=2`). */
export interface Variant {
  quant: "n64" | "fp32";
  top_k?: number | null;
  label: string;
}

/** A side as `run_start` takes it (`run_plan`'s `run_sides`). */
export interface RunSideArg {
  model: string;
  variant?: { quant?: "n64" | "fp32"; top_k?: number };
  adapter?: string | null;
  adapter_scale?: number;
}

/** A slot of the arena as the page keeps it and `run_plan` takes it: the model, and its
    own precision or top-k where it does not follow the strip (`null`). */
export interface Slot {
  model: string;
  quant: "fp32" | "n64" | null;
  top_k: number | null;
}

export interface PlanSide {
  slot: number;
  model_id: string;
  display_name: string;
  variant: Variant;
  /** The slot has a precision or a top-k of its own. */
  own: boolean;
  resolved: string;
  n64_tps: number | null;
}

/** The memory guard's numbers for a plan or a refusal: what is needed and what there is. */
export interface Assessment {
  plan?: string;
  message?: string;
  needed_bytes?: number;
  available_bytes?: number | null;
  policy?: string;
}

export interface AskFirst {
  limit_bytes: number;
  estimate_bytes: number;
  exceeded: boolean;
  models: { model_id: string; bytes: number }[];
}

export interface RunPlan extends Envelope {
  slots: Slot[];
  sides: PlanSide[];
  run_sides: RunSideArg[];
  problems: { slot: number; message: string }[];
  /** Present only when "Ask before loading more than" is set. */
  ask_first?: AskFirst;
  preflight: { verdict: string; assessment: Assessment };
}

export interface RunStart extends Envelope {
  run_id: string;
  state: string;
  seed: number;
  prompt: string;
  prompt_tokens: number;
  sides: { side: number; model_id: string; variant: Variant; n64_tps: number | null }[];
}

/** One token as a run holds it; a retune leaves a mark between two tokens instead. */
export interface RunTokenState {
  id: number;
  piece: string;
  special: boolean;
  logprob: number;
  entropy: number;
  rank: number;
}
export type RunItem = RunTokenState | { marker: string };

export interface RunSideState {
  side: number;
  model_id: string;
  variant: Variant;
  prefix: PieceOfPrefix[];
  text: string;
  tokens?: RunItem[];
  generated: number;
  /** Tokens sampled and not yet shown (a paced run). */
  pending: number;
  mac_tps?: number;
  n64_tps: number | null;
  prime?: { prompt_tokens: number; dropped: number; ms?: number } | null;
  stop_reason?: string;
  flagged?: string;
}

export interface PairSide {
  id: number;
  piece: string;
  special: boolean;
  logprob: number;
  entropy: number;
}

export interface Compare {
  pair: {
    a: number;
    b: number;
    common: number;
    same_tokens: number;
    first_difference: number | null;
    rows: { index: number; a?: PairSide | null; b?: PairSide | null; delta?: number | null }[];
  };
  summary: { side: number; n: number; mean_logprob: number | null; ppl: number | null; mean_entropy: number | null; mac_tps?: number | null; n64_tps: number | null; differs_at: number | null }[];
  agreement: (number | null)[][];
}

export interface RunFlagMark {
  side?: number;
  label?: string;
  winner?: number;
  flag_id: string;
}

export interface RunState extends Envelope {
  run_id: string;
  state: "running" | "finished" | "stopped" | "failed";
  seed: number;
  prompt: string;
  params: { chat: boolean; max_tokens: number; pace: boolean; stop: string; temperature: number; top_p: number };
  retuned: boolean;
  sides: RunSideState[];
  compare?: Compare;
  flags: RunFlagMark[];
  started_utc?: string;
  error?: string;
}

/** `run_state {}`: the runs of this window. */
export interface RunList extends Envelope {
  runs: { run_id: string; state: string; sides: number; started_utc?: string }[];
}

export interface RunRetune extends Envelope {
  run_id: string;
  variant: Variant;
  marker?: string;
  continued: boolean;
  generated: number;
  dropped: number;
  pace?: boolean;
}

export interface FlagReceipt {
  ledger: string;
  records: number;
  flag: { id: string; kind: string; label: string; model: string; preview: string };
}

export interface RunFlagResult extends Envelope {
  run_id: string;
  flag_ids: string[];
  report: FlagReceipt;
}

export interface Prompt {
  id: string;
  category: string;
  mode: string;
  text: string;
  source: string;
  tokens: number;
}

export interface Prompts extends Envelope {
  prompts: Prompt[];
  files: { path: string; prompts: number }[];
}

declare module "./common" {
  interface OpResults {
    run_plan: RunPlan;
    run_start: RunStart;
    run_retune: RunRetune;
    run_stop: RunState;
    /** With a run id: that run. Without: the list of this window's runs. */
    run_state: RunState | RunList;
    run_flag: RunFlagResult;
    run_close: Envelope & { run_id: string; closed: boolean };
    prompts: Prompts;
  }
}
