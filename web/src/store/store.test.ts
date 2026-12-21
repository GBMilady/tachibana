import { describe, expect, it, vi } from "vitest";
import { call } from "../bus/client";
import type * as Client from "../bus/client";
import { dispatch } from "../bus/events";
import { fixtures, serverShows } from "../bus/fake";
import evalJob from "../fixtures/eval_job.json";
import settingsSession from "../fixtures/settings_session.json";
import { ACTION, MENU, PANE, SETTING, VALUE, VIEW } from "../gen/ids";
import type { JobStatus, SettingRow, SettingsGet } from "../types/common";
import type { BusEvent } from "../types/events";
import { addJob, applyJobEvent, followJobs, isLive, jobs, jobsLine } from "./jobs";
import { applyResourcesEvent, bytes, memoryReadout } from "./resources";
import { rowOf, sameValue, savedText, shownValue, stepped } from "./settings";
import { createStore, patch } from "./store";
import { actionOf, appliesTo, hintsFor, keyReference, menuEntries, stripControls, whereItApplies } from "./tables";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn() }));

const d = fixtures.describe;
const row = (key: string): SettingRow => {
  const found = rowOf(fixtures.settings, key);
  if (!found) throw new Error(key);
  return found;
};
const event = (e: { topic: string; kind: string; data: unknown }, seq = 0): BusEvent => ({ seq, at_ms: 0, topic: e.topic, kind: e.kind, data: e.data as Record<string, unknown> });

describe("a store", () => {
  it("tells its subscribers of a new value, and of nothing when the value is the same", () => {
    const s = createStore({ a: 1, b: "x" });
    const heard = vi.fn();
    const stop = s.subscribe(heard);
    patch(s, { a: 2 });
    s.set((last) => last);
    expect(heard).toHaveBeenCalledTimes(1);
    expect(s.get()).toEqual({ a: 2, b: "x" });
    stop();
    patch(s, { a: 3 });
    expect(heard).toHaveBeenCalledTimes(1);
  });
});

describe("the tables", () => {
  it("lists in every menu exactly the table's entries for the view", () => {
    for (const view of d.views) {
      for (const menu of Object.values(MENU)) {
        const entries = menuEntries(d, menu, view.id);
        const rows = d.actions.filter((a) => a.menu === menu);
        if (menu === MENU.Own) {
          // the view's own menu: its rows and no others, in table order
          expect(entries.map((e) => e.action)).toEqual(rows.filter((a) => appliesTo(a, view.id)));
          expect(entries.every((e) => e.here)).toBe(true);
          continue;
        }
        // one entry per action, in table order, wherever it applies
        expect(entries.map((e) => e.action.id)).toEqual([...new Set(rows.map((a) => a.id))]);
        for (const e of entries) {
          const mine = rows.filter((a) => a.id === e.action.id && appliesTo(a, view.id));
          expect(e.here).toBe(mine.length > 0);
          // the row shown is the view's own where there is one
          if (mine.length) expect(e.action).toBe(mine[0]);
        }
      }
    }
  });

  it("shows the view's own row of an action that has one per view", () => {
    expect(actionOf(d, ACTION.sampling_max, VIEW.chat)?.label).toBe("Reply cap");
    expect(actionOf(d, ACTION.sampling_max, VIEW.playground)?.label).toBe("Max new tokens");
    expect(actionOf(d, ACTION.run, VIEW.arena)?.label).toBe("Run all");
    const zoom = actionOf(d, ACTION.arena_zoom, VIEW.chat);
    expect(zoom && whereItApplies(d, zoom)).toBe("the arena");
    const seed = actionOf(d, ACTION.sampling_seed, VIEW.eval);
    expect(seed && whereItApplies(d, seed)).toBe("the playground, the arena and the chat");
  });

  it("builds a strip of the view's controls: values first, then its buttons", () => {
    for (const view of d.views) {
      const strip = stripControls(d, view.id);
      expect(strip.every((a) => !!a.strip && appliesTo(a, view.id))).toBe(true);
      expect(new Set(strip.map((a) => a.id)).size).toBe(strip.length);
      const firstButton = strip.findIndex((a) => a.ctl === "button");
      if (firstButton >= 0) expect(strip.slice(firstButton).every((a) => a.ctl === "button")).toBe(true);
      // every strip row of the table that applies is there
      expect(new Set(strip.map((a) => a.id))).toEqual(new Set(d.actions.filter((a) => a.strip && appliesTo(a, view.id)).map((a) => a.id)));
    }
    const playground = stripControls(d, VIEW.playground);
    expect(playground.map((a) => a.strip).slice(0, 4)).toEqual(["temp", "top-p", "max", "seed"]);
    expect(playground.find((a) => a.ctl === "button")?.strip_first).toBe(true);
    expect(stripControls(d, VIEW.chat).some((a) => a.value === VALUE.top_k)).toBe(true);
  });

  it("orders the keys of a pane by rank and names every pane of every view", () => {
    for (const view of d.views) {
      for (const pane of view.panes) {
        const hints = hintsFor(d, view.id, pane.id);
        const ranks = hints.map((a) => a.rank);
        expect(ranks).toEqual([...ranks].sort((a, b) => a - b));
        expect(hints.every((a) => a.panes.includes(pane.id) && appliesTo(a, view.id))).toBe(true);
      }
    }
    expect(hintsFor(d, VIEW.playground, PANE.normal).map((a) => a.hint).slice(0, 2)).toEqual(["run", "prompt"]);
    expect(hintsFor(d, VIEW.playground, PANE.menubar).map((a) => a.hint)).toContain("choose");
  });

  it("writes the key reference from the rows with help, the view in front first", () => {
    const groups = keyReference(d, VIEW.chat);
    expect(groups[0]?.title).toBe("Chat");
    expect(groups[1]?.title).toBe("");
    const lines = groups.flatMap((g) => g.lines);
    expect(new Set(lines)).toEqual(new Set(d.actions.filter((a) => a.help)));
    expect(lines.length).toBe(new Set(lines).size);
  });
});

describe("a setting", () => {
  it("is shown as a person reads it", () => {
    expect(shownValue(row(SETTING.sampling_temperature))).toBe("0.7");
    expect(shownValue(row(SETTING.tui_pace))).toBe("off");
    expect(shownValue(row(SETTING.eval_files))).toBe("none");
    expect(shownValue(row(SETTING.paths_reports))).toBe("<root>/reports");
    expect(shownValue(row(SETTING.sampling_top_p), 0.95)).toBe("0.95");
    // the value in force is printed as the server prints it
    expect(shownValue(row(SETTING.sampling_precision))).toBe("N64-QAT");
    expect(shownValue(row(SETTING.chat_ctx_cap))).toBe("the model's own");
    expect(shownValue(row(SETTING.display_theme))).toBe("Tokyo Night");
    expect(shownValue({ ...row(SETTING.sampling_seed), shown: "as the server says" })).toBe("as the server says");
    // another value of the setting: by its label where the row has one
    expect(shownValue(row(SETTING.sampling_precision), "fp32")).toBe("FP32");
    expect(shownValue(row(SETTING.display_theme), "catppuccin-latte")).toBe("Catppuccin Latte");
    expect(shownValue(row(SETTING.display_density), "roomy")).toBe("roomy");
    // and every row of the fixture carries the server's text
    expect(fixtures.settings.settings.every((r) => typeof r.shown === "string")).toBe(true);
    // the tests' own server prints a value as the real one does (the fixtures agree)
    for (const r of fixtures.settings.settings) expect(serverShows(r, r.value), r.key).toBe(r.shown);
    for (const r of (settingsSession.after as unknown as SettingsGet).settings) expect(serverShows(r, r.value), r.key).toBe(r.shown);
  });

  it("steps by its own definition and stops at its limits", () => {
    const temperature = row(SETTING.sampling_temperature);
    expect(stepped(temperature, 1)).toBe(0.8);
    expect(stepped(temperature, -1)).toBe(0.6);
    expect(stepped(temperature, 1, 2)).toBe(2);
    expect(stepped(temperature, -1, 0)).toBe(0);
    expect(stepped(temperature, 1, 0.1 + 0.2)).toBe(0.4);

    const seed = row(SETTING.sampling_seed);
    expect(stepped(seed, 1)).toBe(43);
    expect(stepped(seed, -1, 0)).toBe(0);
    expect(stepped(seed, 1, 999999999)).toBe(999999999);

    // a whole number that doubles and halves: the row says so
    const max = row(SETTING.sampling_max_tokens);
    expect(max.step).toBe("double");
    expect(stepped(max, 1)).toBe(256);
    expect(stepped(max, 1, 128)).toBe(256);
    expect(stepped(max, -1, 128)).toBe(64);
    expect(stepped(max, 1, 4096)).toBe(4096);
    expect(stepped(max, -1, 1)).toBe(1);

    const precision = row(SETTING.sampling_precision);
    expect(stepped(precision, 1, "fp32")).toBe("n64-qat");
    expect(stepped(precision, 1, "n64-qat")).toBe("fp32");
    expect(stepped(precision, -1, "fp32")).toBe("n64-qat");

    expect(stepped(row(SETTING.tui_heat), 1, false)).toBe(true);
    expect(stepped(row(SETTING.tui_heat), -1, true)).toBe(false);

    // words first, then the numbers, as one line that stops at both ends
    const topK = row(SETTING.sampling_top_k);
    expect(stepped(topK, 1, "native")).toBe(2);
    expect(stepped(topK, 1, 2)).toBe(4);
    expect(stepped(topK, 1, 4)).toBe(4);
    expect(stepped(topK, -1, 4)).toBe(2);
    expect(stepped(topK, -1, 2)).toBe("native");
    expect(stepped(topK, -1, "native")).toBe("native");
    // a word-or-number setting steps its number by its own step, not by one
    const cap = row(SETTING.chat_ctx_cap);
    expect(stepped(cap, 1, "model")).toBe(64);
    expect(stepped(cap, 1, 64)).toBe(128);
    expect(stepped(cap, -1, 128)).toBe(64);
    expect(stepped(cap, -1, 64)).toBe("model");
    expect(stepped(cap, 1, 65536)).toBe(65536);
    const measure = row(SETTING.display_measure);
    expect(stepped(measure, 1)).toBe(110);
    expect(stepped(measure, -1)).toBe(90);
    expect(stepped(measure, 1, 200)).toBe(200);
    expect(stepped(measure, -1, 60)).toBe("pane");
    expect(stepped(row(SETTING.memory_arena_limit_mb), 1, 256)).toBe(512);
    expect(stepped(row(SETTING.memory_headroom_mb), 1, "auto")).toBe(0);
    expect(stepped(row(SETTING.memory_headroom_mb), 1, 0)).toBe(256);
    // a whole number with a step of its own
    expect(stepped(row(SETTING.chat_reply_cap), 1)).toBe(136);
    expect(stepped(row(SETTING.mouse_dwell_ms), -1)).toBe(350);
    const history = row(SETTING.chat_history);
    expect(stepped(history, 1, "fit")).toBe("all");
    expect(stepped(history, 1, "all")).toBe(0);
    expect(stepped(history, -1, 0)).toBe("all");

    // what cannot step stays
    expect(stepped(row(SETTING.chat_system), 1, "x")).toBe("x");
    expect(sameValue(stepped(row(SETTING.eval_files), 1), row(SETTING.eval_files).value)).toBe(true);
  });

  it("says where a save went, or why it did not", () => {
    expect(savedText(settingsSession.saved as never)).toBe("not saved: this run has no settings file");
    expect(savedText(settingsSession.set as never)).toBe("");
    expect(savedText({ saved: { path: "p/settings.json", sha256: "x", written: true } } as never)).toBe("saved to p/settings.json");
    expect(savedText({ saved: { path: "p", sha256: "x", written: false } } as never)).toBe("unchanged");
  });

  it("the recorded session ends in the rows the core then reports", () => {
    const after = settingsSession.after as unknown as SettingsGet;
    for (const [key, value] of Object.entries(settingsSession.set.set)) expect(rowOf(after, key)?.value).toBe(value);
    expect(settingsSession.events.map((e) => [e.topic, e.kind, e.data.keys])).toEqual([["settings", "changed", Object.keys(settingsSession.set.set)]]);
  });
});

describe("the memory guard's books", () => {
  it("are read out as policy, reserved and available", () => {
    expect(bytes(128 * 2 ** 20)).toBe("128 MiB");
    expect(bytes(192 * 2 ** 30)).toBe("192.0 GiB");
    expect(memoryReadout(fixtures.resources)).toEqual({ policy: "enforce", figures: "0 MiB / 32.0 GiB" });
    expect(memoryReadout(null)).toEqual({ policy: "", figures: "" });
  });

  it("follow a `changed` event", () => {
    const next = applyResourcesEvent(fixtures.resources, event({ topic: "resources", kind: "changed", data: { reserved_bytes: 3 * 2 ** 20, available_bytes: 2 ** 30, effective_policy: "off", effective_scope: "process" } }));
    expect(memoryReadout(next)).toEqual({ policy: "off", figures: "3 MiB / 1.0 GiB" });
    expect(applyResourcesEvent(fixtures.resources, event({ topic: "resources", kind: "warning", data: { message: "m" } }))).toBe(fixtures.resources);
  });
});

describe("the jobs", () => {
  it("fed the recorded stream of a job end in the state its status shows", () => {
    const queued = evalJob.queued as unknown as JobStatus;
    const status = evalJob.status as unknown as JobStatus;
    let list: JobStatus[] = [queued];
    expect(jobsLine(list)).toBe("1 job, 1 running");
    for (const e of evalJob.events) {
      const next = applyJobEvent(list, event(e));
      expect(next).not.toBeNull();
      list = next ?? list;
    }
    expect(list[0]?.state).toBe(status.state);
    expect(list[0]?.progress).toEqual(status.progress);
    expect(isLive(list[0] as JobStatus)).toBe(false);
    expect(jobsLine(list)).toBe("1 job");
    expect(jobsLine([])).toBe("no jobs");
  });

  it("do not know a job another window started until the list is read again", () => {
    expect(applyJobEvent([], event({ topic: "job:other", kind: "state", data: { state: "running" } }))).toBeNull();
  });

  it("read the list once at a time when a job of another window announces itself", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => (release = resolve));
    vi.mocked(call).mockImplementation((async () => {
      await gate;
      return { jobs: [evalJob.status] };
    }) as never);
    jobs.set([]);
    const stop = followJobs();
    // a burst of events of a job this window has never heard of
    evalJob.events.forEach((e, i) => dispatch(event(e, i + 1)));
    expect(call).toHaveBeenCalledTimes(1);
    release();
    // what arrived while the list was being read is not lost: it is read once more
    await vi.waitFor(() => expect(call).toHaveBeenCalledTimes(2));
    await vi.waitFor(() => expect(jobs.get().map((j) => j.state)).toEqual(["done"]));
    stop();
  });

  it("take the first status of a job the page started", async () => {

    jobs.set([]);
    addJob(evalJob.queued as unknown as JobStatus);
    addJob(evalJob.status as unknown as JobStatus);
    expect(jobs.get().map((j) => j.state)).toEqual(["done"]);
  });
});
