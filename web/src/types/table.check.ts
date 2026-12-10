// The fixtures of the table views held against the types the page reads of them. `tsc`
// checks this file with the rest: a field the page reads that the core does not send, or
// sends in another shape, is a type error here. Nothing imports it at run time.

import evalJson from "../fixtures/eval_job.json";
import formsJson from "../fixtures/forms.json";
import settingsJson from "../fixtures/settings_get.json";
import type { JobStatus, SettingsGet, Widen } from "./common";
import type { EvalResult, EvalRow } from "./eval";
import type { FormNode, ResultView, TableSection } from "./lab";

// the eval job: its first status, its result, and each row as an event carries it
evalJson.queued satisfies Widen<JobStatus>;
evalJson.status.result satisfies Widen<EvalResult>;
evalJson.status.result.report.results[0] satisfies Widen<EvalRow> | undefined;

// a result as a view: the summary, the sections (this job has two tables), the actions
evalJson.view satisfies Widen<Omit<ResultView, "sections" | "actions" | "result">>;
evalJson.view.sections[0] satisfies Widen<TableSection> | undefined;

// the form of an operation: a tree of fields
formsJson.generate.fields satisfies Widen<Pick<FormNode, "key" | "kind" | "tag" | "required" | "description" | "open">>;
formsJson.generate.fields.children[0] satisfies Widen<Pick<FormNode, "key" | "kind" | "tag" | "required" | "description" | "open">> | undefined;

// the settings: every row has what the Settings view draws
settingsJson satisfies Widen<Pick<SettingsGet, "settings" | "profile" | "file" | "mode">>;

export {};
