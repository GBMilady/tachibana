// A stand-in for the server in tests: it answers the operations the shell calls with the
// committed fixtures (real answers of the binary on the fixture root), and keeps the
// settings as a session would. Nothing imports this file at run time.
//
//   import type * as Client from "../bus/client";
//   vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn() }));
//   const server = fakeServer();
//   vi.mocked(call).mockImplementation(server.answer as never);

import describeJson from "../fixtures/describe.json";
import jobsJson from "../fixtures/jobs.json";
import modelInfoJson from "../fixtures/model_info.json";
import modelsJson from "../fixtures/models.json";
import resourcesJson from "../fixtures/resources.json";
import settingsJson from "../fixtures/settings_get.json";
import { OP } from "../gen/ids";
import type { OpName } from "../gen/ops";
import type { Describe, Jobs, ModelInfo, Models, Resources, SettingRow, SettingsGet, SettingsSet, SettingValue } from "../types/common";

/** The fixtures as the page's types (a JSON module's strings are plain strings). */
export const fixtures = {
  describe: describeJson as unknown as Describe,
  settings: settingsJson as unknown as SettingsGet,
  models: modelsJson as unknown as Models,
  resources: resourcesJson as unknown as Resources,
  jobs: jobsJson as unknown as Jobs,
  modelInfo: modelInfoJson as unknown as ModelInfo,
};

/** A value as the server prints it in a row's `shown` (`Def::show` of src/settings.rs,
    written out again here so that a test's server answers as the real one does). */
export function serverShows(row: SettingRow, value: SettingValue): string {
  if (typeof value === "boolean") return value ? "on" : "off";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  if (value === null) return row.type === "profile_name" ? "none" : (row.default_place ?? "none");
  if (Array.isArray(value)) return value.length ? value.join(", ") : "none";
  const at = row.choices?.indexOf(value) ?? -1;
  if (at >= 0) return row.labels?.[at] ?? value;
  // (a word of a word-or-number setting has a label only the server knows: the fixture's
  // own row has it for the word it holds)
  const kept = fixtures.settings.settings.find((r) => r.key === row.key);
  if (kept && kept.value === value) return kept.shown;
  if (row.type === "sort" && value === "run") return "run order";
  return value === "" && row.type === "text" ? "empty" : value;
}

export interface FakeCall {
  op: OpName;
  arguments: Record<string, unknown>;
  scope?: string;
}

export interface FakeServer {
  /** Every call made, in order. */
  calls: FakeCall[];
  /** The settings as this server holds them now. */
  settings: SettingsGet;
  /** The models it lists (a test may put its own in). */
  models: Models;
  /** Answers of operations the fixtures do not cover, by name. */
  more: Partial<Record<OpName, (args: Record<string, unknown>) => unknown>>;
  answer: (op: OpName, args: Record<string, unknown>, options?: { scope?: string }) => Promise<unknown>;
}

export function fakeServer(): FakeServer {
  const envelope = { schema: "", tool: fixtures.describe.tool };
  const server: FakeServer = {
    calls: [],
    settings: structuredClone(fixtures.settings),
    models: structuredClone(fixtures.models),
    more: {},
    answer: async (op, args, options) => {
      server.calls.push({ op, arguments: args, ...(options?.scope ? { scope: options.scope } : {}) });
      const own = server.more[op];
      if (own) return own(args);
      switch (op) {
        case OP.describe:
          return fixtures.describe;
        case OP.settings_get:
          return structuredClone(server.settings);
        case OP.models:
          return structuredClone(server.models);
        case OP.resources:
          return fixtures.resources;
        case OP.jobs:
          return fixtures.jobs;
        case OP.model_info:
          return fixtures.modelInfo;
        case OP.settings_set: {
          const values = (args.values ?? {}) as Record<string, SettingValue>;
          const saved = args.scope === "saved";
          for (const row of server.settings.settings) {
            if (!(row.key in values)) continue;
            const value = values[row.key];
            row.value = value === null || value === undefined ? row.default : value;
            row.shown = serverShows(row, row.value);
            row.source = value === null ? "builtin" : saved ? "saved" : "session";
            row.from = value === null ? "built in" : saved ? "saved" : "this session";
          }
          const answer: SettingsSet = { ...envelope, scope: saved ? "saved" : "session", set: values, cleared: [], session: {}, ...(saved ? { not_saved: "this run has no settings file" } : {}) };
          return answer;
        }
        default:
          return envelope;
      }
    },
  };
  return server;
}
