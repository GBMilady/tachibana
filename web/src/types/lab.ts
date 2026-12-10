// What the Lab reads: the form of an operation (`describe {what: ["form"], op}`), a result
// as a view (`result_view`), a directory (`fs_list`) and a form file (`form_save`,
// `form_load`). Written from the core's own description of the shapes (the module docs of
// `ops::form` and `ops::view`) and checked against the fixtures in `types/table.check.ts`.

import type { RoleName } from "../gen/ids";
import type { OpName } from "../gen/ops";
import type { Envelope } from "./common";

// ---- forms ---------------------------------------------------------------------------------

export type NodeKind = "str" | "int" | "num" | "bool" | "enum" | "model" | "models" | "path" | "numbers" | "choices" | "sum" | "array" | "object" | "union" | "raw";

/** One alternative of a tagged union: the value of its tag and the fields it has. */
export interface Alternative {
  value: unknown;
  description: string;
  /** In a weighted sum: the field a term is about (`token` in `token:5`). */
  operand?: string;
  children: FormNode[];
}

/** A field of a form. */
export interface FormNode {
  key: string;
  kind: NodeKind;
  /** The kind in words, for the edge of a row: `text`, `1 or more`, `yes/no`. */
  tag: string;
  required: boolean;
  description: string;
  /** Whether a group starts unfolded. */
  open: boolean;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  /** The values of an `enum`, and of the items of a `choices` list. */
  choices?: unknown[];
  /** The fields of an `object`; of a `union`, those of its first alternative. */
  children?: FormNode[];
  /** The field of one new item of a list. */
  item?: FormNode;
  /** `numbers`: whole numbers only. */
  integer?: boolean;
  /** `raw`: the JSON types its schema allows (none: any). */
  types?: string[];
  /** `union`: the property whose value tells the alternatives apart. */
  tag_key?: string;
  alternatives?: Alternative[];
}

export interface FormOf extends Envelope {
  form: { op: OpName; fields: FormNode };
}

// ---- result views --------------------------------------------------------------------------

/** One run of text of a header, a footer or a detail line. */
export interface Seg {
  text: string;
  role: RoleName;
  bold?: boolean;
  /** 0 to 1: shown by strength in place of the role. */
  level?: number;
}
export type Line = Seg[];

export interface ViewToken {
  piece: string;
  logprob?: number;
}

interface SectionBase {
  title: string;
  header: Line[];
  footer: Line[];
  /** A section that was opened from the one before it (a drilled cell). */
  child?: boolean;
}

export interface HeatCell {
  v: number | null;
  /** What the cell shows. */
  text: string;
  /** Its value in full. */
  num?: string;
  detail?: string[];
}

export interface HeatmapSection extends SectionBase {
  kind: "heatmap";
  rows: string[];
  cols: string[];
  cells: HeatCell[][];
  scale: { min: number | null; max: number | null; diverging: boolean };
  /** A cell opens as a section of its own: `result_view {.., drill: {section, row, col}}`. */
  drill?: boolean;
  row_bars?: boolean;
}

export interface BarItem {
  label: string;
  value: number;
  display: string;
  tone: RoleName;
  lo?: number;
  hi?: number;
}

export interface BarsSection extends SectionBase {
  kind: "bars";
  items: BarItem[];
  min: number;
  max: number;
}

export interface TableSection extends SectionBase {
  kind: "table";
  columns: { key: string; label: string; num: boolean }[];
  /** The values, for sorting. */
  rows: unknown[][];
  /** What each cell shows (null in a recording: a figure that differs between runs). */
  text: (string | null)[][];
  sort?: { column: number; descending: boolean };
  /** The lines about each row. */
  detail?: Line[][];
  /** A selector line: one chip per row, shared by the sections of the same `group`. */
  select?: { label: string; items: string[]; group: string };
}

export interface ScatterPoint {
  x: number;
  y: number;
  /** The group of the point under each of `by`. */
  groups: string[];
  label: string;
}

export interface ScatterSection extends SectionBase {
  kind: "scatter";
  points: ScatterPoint[];
  /** What the points can be coloured by. */
  by: string[];
  /** The groups of each `by`, in the order they take the roles. */
  groups: string[][];
  /** The `by` to start with. */
  mode: number;
  roles: RoleName[];
  bounds: { x0: number; x1: number; y0: number; y1: number } | null;
}

export interface TextSide {
  label: string;
  text: string;
  tokens: ViewToken[];
}

export interface TextPairSection extends SectionBase {
  kind: "text_pair";
  a: TextSide;
  b: TextSide;
  /** The two texts are the same for this many tokens. */
  common: number;
  first_difference?: number;
}

export interface TokensSection extends SectionBase {
  kind: "tokens";
  rows: { label: string; tokens: ViewToken[] }[];
  tokens: ViewToken[];
}

export interface LinesSection extends SectionBase {
  kind: "lines";
  lines: string[];
}

export type Section = HeatmapSection | BarsSection | TableSection | ScatterSection | TextPairSection | TokensSection | LinesSection;
export type SectionKind = Section["kind"];

export interface SummaryField {
  key: string;
  value: unknown;
  /** The value rounded for a person. */
  display: string;
  /** 0: what was asked; 1: what came of it. */
  group: number;
  path: string;
}

export interface SummaryFold {
  key: string;
  kind: "object" | "array";
  count: number;
  /** What the closed fold says: `4 fields`, `2 items`. */
  display: string;
  path: string;
}

export interface Summary {
  text?: string | null;
  text_key?: string;
  fields: SummaryField[];
  folded: SummaryFold[];
}

/** A call a result offers. */
export interface ViewAction {
  id: "add_site" | "requery" | "add_term";
  label: string;
  op: OpName;
  arguments: Record<string, unknown>;
  /** The section it belongs to. */
  section: number;
  /** `add_site`: the argument to ask for, and the sites already drawn. */
  ask?: string;
  sites?: string[];
  /** `requery`: the arguments for each row of the table (null: the row offers none). */
  rows?: (Record<string, unknown> | null)[];
  /** `add_term`: each row as a term of a direction. */
  terms?: (Record<string, unknown> | null)[];
}

export interface ResultView extends Envelope {
  /** The schema that chose the sections. */
  result_schema?: string;
  title: string;
  op?: OpName;
  summary: Summary;
  sections: Section[];
  actions: ViewAction[];
  /** The result itself, with every digit. */
  result: unknown;
}

// ---- files ---------------------------------------------------------------------------------

export interface FsEntry {
  name: string;
  kind: "dir" | "file";
  bytes?: number;
}

export interface FsList extends Envelope {
  dir: string;
  parent?: string;
  /** Where `~` goes. */
  home: string;
  hidden: boolean;
  entries: FsEntry[];
  /** Why the directory lists nothing. */
  error?: string;
  /** The row to put the cursor on. */
  select?: string;
  /** What a typed prefix completes to. */
  completion?: string | null;
  truncated?: boolean;
}

export interface FormSaved extends Envelope {
  path: string;
  bytes: number;
}

export interface FormLoaded extends Envelope {
  path: string;
  op: string | null;
  arguments: Record<string, unknown>;
}

declare module "./common" {
  interface OpResults {
    result_view: ResultView;
    fs_list: FsList;
    form_save: FormSaved;
    form_load: FormLoaded;
  }
}
