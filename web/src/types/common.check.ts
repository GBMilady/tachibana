// Every fixture the shell reads, checked against the type the page reads it through. This
// file has no run-time content: `tsc --noEmit` is the test.

import describe from "../fixtures/describe.json";
import jobs from "../fixtures/jobs.json";
import modelInfo from "../fixtures/model_info.json";
import models from "../fixtures/models.json";
import resources from "../fixtures/resources.json";
import settingsGet from "../fixtures/settings_get.json";
import settingsSession from "../fixtures/settings_session.json";
import evalJob from "../fixtures/eval_job.json";
import type { Describe, Jobs, JobStatus, ModelInfo, Models, Resources, SettingsGet, SettingsSet, Widen } from "./common";
import type { BusEvent, SettingsChanged } from "./events";

describe satisfies Widen<Describe>;
settingsGet satisfies Widen<SettingsGet>;
models satisfies Widen<Models>;
modelInfo satisfies Widen<ModelInfo>;
resources satisfies Widen<Resources>;
jobs satisfies Widen<Jobs>;
settingsSession.set satisfies Widen<SettingsSet>;
settingsSession.saved satisfies Widen<SettingsSet>;
settingsSession.after satisfies Widen<SettingsGet>;
settingsSession.events satisfies Widen<Omit<BusEvent<SettingsChanged>, "seq" | "at_ms">>[];
evalJob.queued satisfies Widen<JobStatus>;
evalJob.status satisfies Widen<JobStatus>;
