// What the page reads of the answers every view shares: the tables of `describe`, the rows
// of `settings_get`, the models, the memory readout, the jobs. Written by hand and checked
// against the fixtures (`types/common.check.ts`): a field read here that the core does not
// send is a type error. Names (ids, keys, op names) come from `gen/`.

import type { ActionId, GuardDialog, LocalName, MenuName, PaneId, RoleName, SettingGroup, SettingKey, ThemeName, ValueName, ViewId } from "../gen/ids";
import type { OpName } from "../gen/ops";

/** What every result carries besides its own fields. */
export interface Envelope {
  schema: string;
  tool: { name: string; version: string };
  generated_utc?: string;
  resource_warning?: unknown;
}

// ---- describe ----------------------------------------------------------------------------

/** What an action does (`describe`, `actions[].effect`): data, interpreted in `actions/effects.ts`. */
export type Effect =
  | { kind: "op"; op: OpName; arguments: Record<string, unknown> }
  | { kind: "setting"; key: SettingKey; scope: "session" | "saved" }
  | { kind: "cycle"; op: OpName; arguments: Record<string, unknown>; arg: string; values: string[] }
  | { kind: "lab"; op: OpName; fill: string[] }
  | { kind: "local"; name: LocalName };

export type Ctl = "none" | "stepper" | "toggle" | "button";

/** A browser's keys where they differ from the terminal's. */
export interface WebKeys {
  mac?: string[];
  other?: string[];
  /** No key in a browser, on any platform. */
  none?: boolean;
}

/** One row of the action table. */
export interface Action {
  /** Empty for a row that is only a hint or a line of the key reference. */
  id: ActionId | "";
  label: string;
  menu?: MenuName;
  tip: string;
  /** The key as it is shown (`t T`, `Ctrl-L`). */
  shown: string;
  /** The keys that do it (more, for a stepper). */
  keys: string[];
  /** The keys that do it the other way (less). */
  back?: string[];
  web?: WebKeys;
  /** The views it applies to; empty: every view. */
  views: ViewId[];
  /** The panes whose status row shows its hint. */
  panes: PaneId[];
  ctl: Ctl;
  strip?: string;
  strip_first: boolean;
  setting?: SettingKey;
  value?: ValueName;
  /** A rule is drawn above its menu entry. */
  sep: boolean;
  rank: number;
  hint?: string;
  help?: string;
  here: boolean;
  effect: Effect;
}

export interface PaneDef {
  id: PaneId;
  name: string;
  /** A text box: plain keys are typed, not taken. */
  text: boolean;
}

export interface ViewDef {
  id: ViewId;
  name: string;
  key: string;
  run_label: string;
  run_label_two?: string;
  stop_label: string;
  tip: string;
  /** The seven names of the bar for this view (the fourth is the view's own). */
  menus: string[];
  panes: PaneDef[];
  strip_note?: string;
  strip_lead?: { name: string; setting: SettingKey };
}

export interface OpInfo {
  name: OpName;
  kind: "sync" | "job";
  /** Index into `groups`. */
  group: number;
  summary: string;
}

export interface ThemeDef {
  name: ThemeName;
  label: string;
  kind: "dark" | "light";
  description: string;
  source: string;
  licence: string;
  roles: Record<RoleName, { hex: string; idx256: number }>;
}

export interface Themes {
  roles: RoleName[];
  default: ThemeName;
  themes: ThemeDef[];
}

export interface Tokens {
  specials: { id: number; text: string }[];
  moods: string[];
  /** The log-probabilities at which the colour steps (`h1`, `h2`, `h3`) begin. */
  heat: number[];
  space: string;
  newline: string;
  tab: string;
  empty: string;
}

export interface Column {
  id: string;
  label: string;
  short: string;
  title: string;
  tip: string;
  unit: string;
  digits?: number;
  tone?: string;
}

/** An answer of a dialog (`describe`, `dialogs`). */
export interface Choice {
  key: string;
  label: string;
  effect: Effect;
  /** The memory-guard scope the call is made in. */
  scope?: string;
}

export interface About {
  name: string;
  version: string;
  operations: number;
  root: string;
  root_source: string;
  strict_root: boolean;
}

export interface Describe extends Envelope {
  actions: Action[];
  views: ViewDef[];
  ops: OpInfo[];
  groups: string[];
  themes: Themes;
  tokens: Tokens;
  columns: { eval: Column[]; arena_pair: Column[]; arena_summary: Column[] };
  dialogs: { memory_guard: Record<GuardDialog, Choice[]> };
  about: About;
}

// ---- settings ----------------------------------------------------------------------------

export type SettingType = "boolean" | "number" | "integer" | "choice" | "word_or_integer" | "text" | "directory" | "paths" | "sort" | "profile_name";
export type SettingValue = boolean | number | string | null | string[];

/** One row of `settings_get`: the definition, the value in force and where it comes from. */
export interface SettingRow {
  key: SettingKey;
  name: string;
  group: SettingGroup;
  type: SettingType;
  tip: string;
  /** The range in words. */
  range: string;
  default: SettingValue;
  value: SettingValue;
  /** `shared`, `profile` or `app`. */
  scope: string;
  source: string;
  /** Where the value comes from, in words. */
  from: string;
  read: boolean;
  /** Whether this caller may set it for the session. */
  settable: boolean;
  minimum?: number;
  maximum?: number;
  /** How one step changes a number: by this much, or `"double"` (doubles and halves). */
  step?: number | "double";
  choices?: string[];
  /** The choices as they are shown, in the order of `choices`. */
  labels?: string[];
  /** The value in force as a person reads it: `on`, `0.7`, `N64-QAT`, `the model's own`. */
  shown: string;
  words?: string[];
  only?: number[];
  default_place?: string;
  /** The directory in force (reports, flag ledger). */
  effective?: string;
  /** The saved value a higher source outranks. */
  saved?: SettingValue;
  env?: string[];
  flag?: string;
  fills?: string[];
}

export interface SettingsGet extends Envelope {
  settings: SettingRow[];
  mode: string;
  file: string | null;
  sha256: string | null;
  problems: string[];
  profile: string | null;
  profiles: unknown[];
  session: Record<string, SettingValue>;
  state?: { last_view?: string; arena_slots?: unknown; browse_dir?: string };
  write_allowed: boolean;
  interactive?: boolean;
  save_target?: string | null;
}

export interface SettingsSet extends Envelope {
  scope: "session" | "saved";
  set: Record<string, SettingValue>;
  cleared: string[];
  session: Record<string, SettingValue>;
  kept?: unknown;
  state?: unknown;
  saved?: { path: string; sha256: string | null; written: boolean };
  not_saved?: string;
}

// ---- models ------------------------------------------------------------------------------

export interface PrecisionCapabilities {
  native_quant: "fp32" | "n64" | string;
  quant_scheme: string;
  is_qat_trained: boolean;
  is_scalefree_ternary: boolean;
  supports_fp32: boolean;
  supports_n64: boolean;
  supported_precisions: string[];
  can_compare_fp32_same_model: boolean;
  fp_counterpart?: string | null;
  note?: string | null;
}

export interface TargetProfile {
  target_label: string;
  host_label: string;
  memory_unit: string;
  est_tok_s?: number | null;
  memory_mb?: number | null;
  quant_scheme: string;
}

export interface Model {
  id: string;
  display_name: string;
  arch: string;
  tag: string;
  family: string;
  stage: string;
  geometry: string;
  quant_line: string;
  notes: string;
  dir: string;
  params: number;
  n64_tps: number | null;
  rdram_mb: number | null;
  target_profile?: TargetProfile | null;
  val_ce: number | null;
  seq_len: number;
  is_moe: boolean;
  n_experts: number;
  native_top_k: number | null;
  support: { status: string; reason?: string };
  precision?: PrecisionCapabilities | null;
}

export interface Models extends Envelope {
  root: string;
  models: Model[];
}

export interface ModelInfo extends Model, Envelope {
  config: Record<string, unknown>;
  warnings: unknown;
}

// ---- resources and jobs ------------------------------------------------------------------

export interface Resources extends Envelope {
  effective_policy: string;
  effective_scope: string;
  jobs_running: number;
  jobs_waiting: number;
  chat_sessions: number;
  session?: { id: number; label: string; policy: string | null };
  status: {
    reserved_bytes: number;
    policy: { default: string; effective: string; process: string | null; environment: string | null };
    system: { available_bytes?: number | null; total_bytes?: number | null };
  };
}

export type JobState = "queued" | "running" | "done" | "failed" | "cancelled";

export interface JobStatus extends Envelope {
  job_id: string;
  op: OpName;
  state: JobState;
  progress: { done: number; total: number; label: string };
  out_dir?: string | null;
  error?: string;
  result?: Record<string, unknown>;
}

export interface Jobs extends Envelope {
  jobs: JobStatus[];
}

// ---- results by operation ----------------------------------------------------------------

/** The result type of the operations the shell calls. A view's package adds its own by
    declaration merging: `declare module "../types/common" { interface OpResults { .. } }`. */
export interface OpResults {
  describe: Describe;
  settings_get: SettingsGet;
  settings_set: SettingsSet;
  settings_profile: SettingsGet;
  models: Models;
  model_info: ModelInfo;
  resources: Resources;
  resources_policy: Envelope & { effective_policy?: string };
  jobs: Jobs;
  job_status: JobStatus;
  job_cancel: JobStatus;
}

/** What `call(op, ..)` resolves to: the op's own type where one is written, else a plain object. */
export type OpResult<K extends OpName> = K extends keyof OpResults ? OpResults[K] : Envelope & Record<string, unknown>;

/** A type with its literal unions widened, for checking a JSON fixture: a JSON module's
    strings are `string`, so `fixture satisfies Widen<T>` checks every field and its shape
    but not that a string is one of the generated names (the Rust side pins those). */
export type Widen<T> = T extends string
  ? string
  : T extends number
    ? number
    : T extends boolean
      ? boolean
      : T extends null | undefined
        ? T
        : T extends readonly (infer U)[]
          ? Widen<U>[]
          : T extends object
            ? { [K in keyof T]: Widen<T[K]> }
            : T;
