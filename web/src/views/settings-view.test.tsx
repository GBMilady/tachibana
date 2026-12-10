import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { perform } from "../actions/effects";
import { call } from "../bus/client";
import type * as Client from "../bus/client";
import { BusError } from "../bus/errors";
import type * as Events from "../bus/events";
import { fakeServer, fixtures } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import { ACTION, OP, PANE, SETTING, VIEW } from "../gen/ids";
import type { ActionId } from "../gen/ids";
import { App } from "../shell/App";
import { models } from "../store/models";
import { resources } from "../store/resources";
import { rowOf, settings } from "../store/settings";
import { ui } from "../store/store";
import { actionOf, tables } from "../store/tables";
import type { SettingRow, SettingType } from "../types/common";
import { everyRow, resetSettingsView, typedValue } from "./Settings";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), cancel: vi.fn(async () => true) }));
vi.mock("../bus/events", async (original) => ({ ...(await original<typeof Events>()), startStream: vi.fn(() => ({ close: () => undefined })) }));

let server: FakeServer;

const callsOf = (op: string) => server.calls.filter((c) => c.op === op);
const last = (op: string) => callsOf(op).at(-1);
const statusText = () => document.querySelector(".status .message")?.textContent ?? "";
const row = (key: string): SettingRow => rowOf(fixtures.settings, key)!;

async function open(): Promise<ReturnType<typeof userEvent.setup>> {
  history.replaceState(null, "", `#/${VIEW.settings}`);
  render(<App />);
  await screen.findByRole("tablist");
  return userEvent.setup();
}

/** The row of a setting in the list, by its name. */
function item(name: string): HTMLElement {
  const list = screen.getByRole("listbox", { name: "Settings" });
  const found = within(list)
    .getAllByRole("option")
    .find((o) => o.firstElementChild?.textContent === name);
  if (!found) throw new Error(`no row named ${name}`);
  return found;
}

function act(id: ActionId): Promise<void> {
  const action = actionOf(fixtures.describe, id, VIEW.settings);
  if (!action) throw new Error(`the action table has no ${id}`);
  return perform(action, 1);
}

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  sessionStorage.clear();
  localStorage.clear();
  resetSettingsView();
  tables.set(null);
  settings.set(null);
  resources.set(null);
  models.set({ root: "", list: [], current: "" });
  ui.set({ ready: false, failed: "", view: VIEW.playground, message: "", messageKind: "", pane: null, menu: null, balloon: null, dialog: null, lab: null });
});

afterEach(cleanup);

describe("the settings view", () => {
  it("draws every setting of settings_get from its row, under its group, and the page's own row after Theme", async () => {
    await open();
    const list = screen.getByRole("listbox", { name: "Settings" });
    const options = within(list).getAllByRole("option");
    // one row a setting, and one more: the theme this browser keeps for itself
    expect(options.length).toBe(fixtures.settings.settings.length + 1);
    for (const r of fixtures.settings.settings) {
      const cells = Array.from(item(r.name).children).map((c) => c.textContent ?? "");
      expect(cells[0]).toBe(r.name);
      expect(cells[1]).toContain(r.shown);
      expect(cells[2]).toBe(r.scope === "app" ? "this app" : r.scope);
      expect(cells[3]).toBe(r.from);
    }
    const names = options.map((o) => o.firstElementChild?.textContent);
    expect(names[names.indexOf(row(SETTING.display_theme).name) + 1]).toBe("Theme in this browser");
    // the groups with their counts, in the core's order; About and the profiles under them
    const groups = within(screen.getByRole("listbox", { name: "Groups" }))
      .getAllByRole("option")
      .map((o) => o.textContent);
    const counted = [...new Set(fixtures.settings.settings.map((r) => r.group))].map((g) => `${g}${everyRow(fixtures.settings).filter((r) => r.group === g).length}`);
    expect(groups).toEqual([...counted, "About"]);
    expect(within(screen.getByRole("listbox", { name: "Profiles" })).getByRole("option").textContent).toBe("● defaultin use");
    // the tab reports the profile; nothing runs from here
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe("6Settingsdefault");
    expect((screen.getByRole("button", { name: /Run$/ }) as HTMLButtonElement).disabled).toBe(true);
    // the detail of the selected row: its tip, its range in the core's words, its key in the file
    const first = fixtures.settings.settings[0]!;
    const detail = document.querySelector(".setting-detail")!;
    expect(detail.textContent).toContain(first.tip);
    expect(detail.textContent).toContain(first.range);
    expect(detail.textContent).toContain(first.key);
    expect(detail.textContent).toContain("t and T change it for the session only");
  });

  it("steps a row of every type that steps by its own definition, and saves each step", async () => {
    const user = await open();
    const steps: [string, unknown, unknown][] = [
      [SETTING.sampling_temperature, 0.8, 0.7],
      [SETTING.sampling_max_tokens, 256, 128],
      [SETTING.sampling_seed_random, true, false],
      [SETTING.sampling_precision, "fp32", "n64-qat"],
      [SETTING.sampling_top_k, 2, "native"],
    ];
    const seen = new Set<SettingType>();
    for (const [key, more, back] of steps) {
      const r = row(key);
      seen.add(r.type);
      await user.click(item(r.name).firstElementChild!);
      await user.keyboard("{ArrowRight}");
      await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [key]: more }, scope: "saved" }));
      // the fake has no settings file, and the page says what the core answered
      await waitFor(() => expect(statusText()).toContain("not saved: this run has no settings file"));
      expect(statusText()).toContain(`${r.name} = `);
      await user.keyboard("{ArrowLeft}");
      await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [key]: back }, scope: "saved" }));
    }
    expect([...seen].sort()).toEqual(["boolean", "choice", "integer", "number", "word_or_integer"]);
    // at a limit nothing is sent
    await user.click(item(row(SETTING.sampling_top_k).name).firstElementChild!);
    const before = callsOf(OP.settings_set).length;
    await user.keyboard("{ArrowLeft}");
    await waitFor(() => expect(statusText()).toContain("is at its limit"));
    expect(callsOf(OP.settings_set).length).toBe(before);
    // Space flips a switch, and a click on an arrow of the cursor row is a step
    await user.click(item(row(SETTING.tui_heat).name).firstElementChild!);
    await user.keyboard(" ");
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.tui_heat]: true }, scope: "saved" }));
    await user.click(item(row(SETTING.chat_reply_cap).name).firstElementChild!);
    await user.click(within(item(row(SETTING.chat_reply_cap).name)).getByRole("button", { name: "more" }));
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.chat_reply_cap]: 136 }, scope: "saved" }));
  });

  it("types a row of every type that is typed, sends what was typed as a value of that type, and shows the core's refusal", async () => {
    const user = await open();
    const typed: [string, string, unknown][] = [
      [SETTING.chat_system, "be brief", "be brief"],
      [SETTING.paths_reports, "out/reports", "out/reports"],
      [SETTING.eval_files, "a.txt, b.jsonl", ["a.txt", "b.jsonl"]],
      [SETTING.eval_sort, "ce asc", "ce asc"],
      [SETTING.sampling_seed, "7", 7],
      [SETTING.chat_ctx_cap, "256", 256],
    ];
    for (const [key, text, value] of typed) {
      const r = row(key);
      await user.click(item(r.name).firstElementChild!);
      await user.keyboard("{Enter}");
      const field = await screen.findByRole("textbox", { name: r.name });
      // the status row names the keys of a field being edited
      expect(ui.get().pane).toBe(PANE.settings_edit);
      await user.clear(field);
      await user.type(field, `${text}{Enter}`);
      await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [key]: value }, scope: "saved" }));
      // the keyboard is back in the list
      await waitFor(() => expect(document.activeElement?.getAttribute("data-pane")).toBe(PANE.settings));
    }
    expect(new Set(typed.map(([key]) => row(key).type))).toEqual(new Set(["text", "directory", "paths", "sort", "integer", "word_or_integer"]));
    // Esc leaves a value as it was
    const calls = callsOf(OP.settings_set).length;
    await user.keyboard("{Enter}");
    await user.type(await screen.findByRole("textbox", { name: row(SETTING.chat_ctx_cap).name }), "9{Escape}");
    expect(callsOf(OP.settings_set).length).toBe(calls);
    // an empty directory is the default place; a word of a word-or-number setting is sent as the word
    expect(typedValue(row(SETTING.paths_reports), "  ")).toBeNull();
    expect(typedValue(row(SETTING.chat_ctx_cap), "model")).toBe("model");
    // what the core refuses is said in the core's words, as an error
    server.more[OP.settings_set] = () => {
      throw new BusError("bad_args", "sampling.temperature must be a number, 0 to 2, got 9");
    };
    await user.click(item(row(SETTING.sampling_temperature).name).firstElementChild!);
    await user.keyboard("{Enter}");
    const field = await screen.findByRole("textbox", { name: "Temperature" });
    await user.clear(field);
    await user.type(field, "9{Enter}");
    await waitFor(() => expect(statusText()).toBe("× Temperature: sampling.temperature must be a number, 0 to 2, got 9"));
  });

  it("puts a setting and a group back to their defaults with one call each", async () => {
    const user = await open();
    await user.click(item(row(SETTING.chat_kv_mode).name).firstElementChild!);
    await user.keyboard("{Delete}");
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.chat_kv_mode]: null }, scope: "saved" }));
    await waitFor(() => expect(statusText()).toContain("KV mode is back to built in: stream"));
    await act(ACTION.settings_group_reset);
    const group = fixtures.settings.settings.filter((r) => r.group === row(SETTING.chat_kv_mode).group).map((r) => r.key);
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: Object.fromEntries(group.map((k) => [k, null])), scope: "saved" }));
  });

  it("says what a saved change did: written, unchanged, or outranked", async () => {
    const user = await open();
    const r = row(SETTING.memory_headroom_mb);
    const path = "settings.json";
    // the environment holds the headroom: a saved value is written and does not come into force
    server.more[OP.settings_set] = (args) => ({ scope: "saved", set: args.values, cleared: [], session: {}, saved: { path, sha256: null, written: true } });
    await user.click(item(r.name).firstElementChild!);
    await user.keyboard("{Enter}");
    const field = await screen.findByRole("textbox", { name: r.name });
    await user.clear(field);
    await user.type(field, "512{Enter}");
    await waitFor(() => expect(statusText()).toBe(`saved: ${r.name} = 512   (${r.from} outranks it: ${r.shown} stays in force)`));
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe("6Settings1 changed");
    server.more[OP.settings_set] = (args) => ({ scope: "saved", set: args.values, cleared: [], session: {}, saved: { path, sha256: null, written: false } });
    await user.click(item(row(SETTING.tui_pace).name).firstElementChild!);
    await user.keyboard(" ");
    await waitFor(() => expect(statusText()).toMatch(/^unchanged: /));
  });

  it("keeps the page's own theme in this browser, and changes nothing on the server", async () => {
    const user = await open();
    const themes = row(SETTING.display_theme).choices!;
    await user.click(item("Theme in this browser").firstElementChild!);
    const before = server.calls.length;
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe(themes[0]));
    expect(localStorage.getItem("tachibana.theme")).toBe(themes[0]);
    // (applies to this browser, and comes from it)
    expect(within(item("Theme in this browser")).getAllByText("this browser").length).toBe(2);
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe(themes[1]));
    // Del: follow the setting again
    await user.keyboard("{Delete}");
    await waitFor(() => expect(localStorage.getItem("tachibana.theme")).toBeNull());
    expect(document.documentElement.dataset.theme).toBe(row(SETTING.display_theme).value);
    expect(server.calls.length).toBe(before);
  });

  it("shows the two settings of the terminal's mouse as unavailable, with the reason", async () => {
    const user = await open();
    const r = row(SETTING.mouse_capture);
    expect(item(r.name).getAttribute("aria-disabled")).toBe("true");
    await user.click(item(r.name).firstElementChild!);
    const before = callsOf(OP.settings_set).length;
    await user.keyboard("{ArrowRight}");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(statusText()).toContain(`${r.name} cannot be changed here`));
    expect(callsOf(OP.settings_set).length).toBe(before);
    expect(document.querySelector(".setting-detail")?.textContent).toContain("unavailable");
  });

  it("filters the settings by name from the groups, and walks groups and profiles with one cursor", async () => {
    const user = await open();
    screen.getByRole("region", { name: "Settings" }).focus();
    await user.keyboard("seed");
    const list = screen.getByRole("listbox", { name: "Settings" });
    await waitFor(() => expect(within(list).getAllByRole("option").length).toBe(fixtures.settings.settings.filter((r) => r.name.toLowerCase().includes("seed")).length));
    expect((screen.getByRole("textbox", { name: "Filter the settings by name" }) as HTMLInputElement).value).toBe("seed");
    // Esc in the field clears it and gives the keyboard back to the groups
    await user.keyboard("{Escape}");
    await waitFor(() => expect(within(list).getAllByRole("option").length).toBe(fixtures.settings.settings.length + 1));
    // Down moves the cursor to the next group and the list follows; Enter goes to its settings
    await user.keyboard("{ArrowDown}");
    const groups = [...new Set(fixtures.settings.settings.map((r) => r.group))];
    const second = fixtures.settings.settings.find((r) => r.group === groups[1])!;
    await waitFor(() => expect(item(second.name).getAttribute("aria-selected")).toBe("true"));
    await user.keyboard("{Enter}");
    expect(document.activeElement?.getAttribute("data-pane")).toBe(PANE.settings);
  });

  it("makes, uses, renames and deletes a profile through settings_profile, as the terminal does", async () => {
    const user = await open();
    const held = server.settings;
    server.more[OP.settings_profile] = (args) => {
      const list = held.profiles as { name: string; extends: string; values: Record<string, unknown> }[];
      if (args.op === "create") list.push({ name: String(args.name), extends: String(args.extends), values: { [SETTING.sampling_seed]: 7 } });
      if (args.op === "use") held.profile = String(args.name);
      if (args.op === "rename") {
        list.find((p) => p.name === args.name)!.name = String(args.to);
        if (held.profile === args.name) held.profile = String(args.to);
      }
      if (args.op === "delete") {
        held.profiles = list.filter((p) => p.name !== args.name);
        if (held.profile === args.name) held.profile = null;
      }
      return { ...structuredClone(held), change: { op: args.op, name: args.name }, saved: { path: "settings.json", sha256: null, written: true } };
    };
    // New profile: a name, then what the terminal's "New profile" makes
    await act(ACTION.settings_profile_new);
    const dialog = await screen.findByRole("dialog", { name: "New profile" });
    await user.type(within(dialog).getByRole("textbox", { name: "name" }), "trial{Enter}");
    await waitFor(() => expect(last(OP.settings_profile)?.arguments).toEqual({ op: "create", name: "trial", extends: "shared", from: "effective" }));
    const profiles = () => within(screen.getByRole("listbox", { name: "Profiles" })).getAllByRole("option");
    await waitFor(() => expect(profiles().map((o) => o.textContent)).toEqual(["● defaultin use", "○ trial"]));
    await waitFor(() => expect(statusText()).toContain("saved: profile trial created"));
    // Enter on it in the groups pane puts it in use
    await user.click(profiles()[1]!);
    await user.keyboard("{Enter}");
    await waitFor(() => expect(last(OP.settings_profile)?.arguments).toEqual({ op: "use", name: "trial" }));
    await waitFor(() => expect(profiles()[1]!.textContent).toBe("● trialin use"));
    // Rename and Delete mean the profile under the cursor
    await act(ACTION.settings_profile_rename);
    const rename = await screen.findByRole("dialog", { name: "Rename profile" });
    const name = within(rename).getByRole("textbox", { name: "name" });
    await user.clear(name);
    await user.type(name, "kept{Enter}");
    await waitFor(() => expect(last(OP.settings_profile)?.arguments).toEqual({ op: "rename", name: "trial", to: "kept" }));
    await waitFor(() => expect(profiles()[1]!.textContent).toBe("● keptin use"));
    await user.click(profiles()[1]!);
    await user.keyboard("{Delete}");
    const sure = await screen.findByRole("dialog", { name: "Delete profile" });
    expect(sure.textContent).toContain("Its 1 override is removed from the settings file. It is in use");
    await user.keyboard("1");
    await waitFor(() => expect(last(OP.settings_profile)?.arguments).toEqual({ op: "delete", name: "kept" }));
    await waitFor(() => expect(profiles().length).toBe(1));
    // no profile: the saved values alone, through settings_set
    await user.click(profiles()[0]!);
    await user.keyboard("{Enter}");
    await waitFor(() => expect(last(OP.settings_set)?.arguments).toEqual({ values: { [SETTING.tui_profile]: null }, scope: "saved" }));
    // with no profile under the cursor and none in use there is nothing to rename
    await act(ACTION.settings_profile_rename);
    await waitFor(() => expect(statusText()).toContain("default is not a profile"));
    // a name the core refuses is said in the core's words
    server.more[OP.settings_profile] = () => {
      throw new BusError("bad_args", "name: a profile name is lower-case letters, digits and hyphens");
    };
    await act(ACTION.settings_profile_new);
    await user.type(within(await screen.findByRole("dialog", { name: "New profile" })).getByRole("textbox", { name: "name" }), "Bad Name{Enter}");
    await waitFor(() => expect(statusText()).toBe("× New profile: name: a profile name is lower-case letters, digits and hyphens"));
  });

  it("shows the settings file with its problems, and keeps markup in a value as text", async () => {
    const lt = "<";
    const hostile = `${lt}img ${"sr"}c=x onerror="document.title=1">`;
    const reports = server.settings.settings.find((r) => r.key === SETTING.paths_reports)!;
    reports.value = hostile;
    reports.shown = hostile;
    server.settings.file = `dir/${hostile}/settings.json`;
    (server.settings as unknown as { problems: unknown[] }).problems = [{ key: SETTING.sampling_seed, invalid: "x", message: `sampling.seed: ${hostile} is not a whole number` }];
    await open();
    expect(within(item(reports.name)).getByText(hostile)).toBeTruthy();
    await act(ACTION.settings_file_show);
    const dialog = await screen.findByRole("dialog", { name: "Settings file" });
    expect(dialog.textContent).toContain(`dir/${hostile}/settings.json`);
    expect(dialog.textContent).toContain(`sampling.seed: ${hostile} is not a whole number`);
    expect(document.querySelector("img, [onerror]")).toBeNull();
    expect(document.title).not.toMatch(/1/);
  });
});
