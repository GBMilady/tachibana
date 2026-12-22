import { act, cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { openDialog, setView } from "../actions/effects";
import { bindingOf, isBrowsers, isClaimed, isTyped } from "../actions/keys";
import { call, quit } from "../bus/client";
import type * as Client from "../bus/client";
import type * as Events from "../bus/events";
import { fakeServer, fixtures } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import { LOCAL, MENU, OP, SETTING, VIEW } from "../gen/ids";
import { models } from "../store/models";
import { useLayoutStore } from "../store/layout";
import { resources } from "../store/resources";
import { settings } from "../store/settings";
import { status, ui } from "../store/store";
import { menuEntries, stripControls, tables, viewDef } from "../store/tables";
import { App } from "./App";
import { openMenu } from "./menus";
import { listWebViews } from "./viewRegistry";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), quit: vi.fn(async () => undefined) }));
vi.mock("../bus/events", async (original) => ({ ...(await original<typeof Events>()), startStream: vi.fn(() => ({ close: () => undefined })) }));

const d = fixtures.describe;
let server: FakeServer;

async function open(): Promise<ReturnType<typeof userEvent.setup>> {
  render(<App />);
  await screen.findByRole("tablist");
  return userEvent.setup();
}

const labelsOf = (menu: HTMLElement) => Array.from(menu.querySelectorAll(".menu-entry .label")).map((e) => e.textContent);
const entryLabels = () => labelsOf(screen.getByRole("menu"));
const disabled = (el: Element) => (el as HTMLButtonElement).disabled;
const sets = () => server.calls.filter((c) => c.op === OP.settings_set).map((c) => c.arguments);

beforeEach(() => {
  server = fakeServer();
  vi.mocked(call).mockImplementation(server.answer as never);
  vi.mocked(quit).mockClear();
  tables.set(null);
  settings.set(null);
  resources.set(null);
  models.set({ root: "", list: [], current: "" });
  ui.set({ ready: false, failed: "", view: VIEW.playground, message: "", messageKind: "", pane: null, menu: null, balloon: null, dialog: null, lab: null });
  history.replaceState(null, "", "#/");
  localStorage.clear();
  useLayoutStore.getState().resetAll("classic");
});

afterEach(() => {
  cleanup();
});

describe("the shell", () => {
  it("draws the five bands from what the server said", async () => {
    await open();
    const def = d.views[0]!;
    // menu bar: the seven names of the view, then the one filled control
    expect(within(screen.getByRole("menubar")).getAllByRole("menuitem").map((m) => m.textContent)).toEqual(def.menus);
    // (below 700 px the seven fold into one button)
    expect(screen.getByRole("button", { name: "Menu ▾" }).className).toContain("menu-fold");
    const run = screen.getByRole("button", { name: /Run$/ });
    expect(run.className).toBe("primary");
    // (the playground can run: a model is highlighted)
    expect(disabled(run)).toBe(false);
    // tabs: digit and name of the six views, the one in front selected
    const tabs = screen.getAllByRole("tab");
    expect(tabs.map((t) => `${t.querySelector(".digit")?.textContent}${t.querySelector(".name")?.textContent}`)).toEqual(d.views.map((v) => v.key + v.name));
    expect(tabs.map((t) => t.getAttribute("aria-selected"))).toEqual(["true", "false", "false", "false", "false", "false"]);
    expect(document.querySelector(".memory")?.textContent).toBe("Memory guardenforce0 MiB / 32.0 GiB");
    // body: the view's panes; the keyboard starts in the first
    expect(screen.getByRole("tabpanel").getAttribute("data-view")).toBe(VIEW.playground);
    expect(document.activeElement?.getAttribute("data-pane")).toBe("normal");
    // strip: the table's controls for the view, a MoE-only one left out for a dense model
    const strip = within(screen.getByRole("toolbar"));
    const controls = stripControls(d, VIEW.playground).filter((a) => a.strip !== "top-k");
    expect([...strip.getAllByRole("spinbutton"), ...strip.getAllByRole("switch"), ...strip.getAllByRole("button").filter((b) => b.classList.contains("btn") || b.classList.contains("ctl"))].length).toBe(controls.length);
    expect(strip.getByRole("spinbutton", { name: "Temperature" }).textContent).toBe("◂temp0.7▸");
    // status: the keys of the pane that has the keyboard, by rank
    const hints = Array.from(document.querySelectorAll(".hint")).map((h) => h.textContent);
    expect(hints.slice(0, 2)).toEqual(["Enterrun", "iprompt"]);
    expect(hints).toContain("F1menus");
    // (the view in front reads its own state besides: its run, the built-in prompts)
    expect(server.calls.map((c) => c.op)).toEqual(expect.arrayContaining([OP.describe, OP.jobs, OP.models, OP.resources, OP.settings_get]));
  });

  it("lists in every menu exactly the table's entries for the view in front", async () => {
    await open();
    for (const view of d.views) {
      setView(view.id);
      await screen.findByRole("tab", { selected: true, name: new RegExp(view.name) });
      for (const [i, menu] of Object.values(MENU).entries()) {
        openMenu(i);
        const rows = await screen.findByRole("menu", { name: view.menus[i] });
        const expected = menuEntries(d, menu, view.id).flatMap((e) => (e.action.effect.kind === "local" && e.action.effect.name === LOCAL.tools_groups ? d.groups : [e.action.label]));
        // the run entry is the only one whose words follow the moment, and nothing runs here
        expect(labelsOf(rows)).toEqual(expected);
        const unavailable = menuEntries(d, menu, view.id).filter((e) => !e.here).map((e) => e.action.label);
        for (const label of unavailable) expect(within(rows).getByText(label).closest("button")?.getAttribute("aria-disabled")).toBe("true");
      }
    }
  });

  it("lists the terminal's Open in a browser as unavailable and says why: the page is in a browser", async () => {
    const user = await open();
    openMenu(Object.values(MENU).indexOf(MENU.Tools));
    const rows = await screen.findByRole("menu", { name: "Tools" });
    const row = d.actions.find((a) => a.effect.kind === "local" && a.effect.name === LOCAL.tools_browser)!;
    const entry = within(rows).getByText(row.label).closest("button")!;
    // in its place, after Resources and before the groups, and marked as not available
    expect(labelsOf(rows).slice(0, 3)).toEqual(["Memory guard until exit", "Resources…", row.label]);
    expect(entry.getAttribute("aria-disabled")).toBe("true");
    // its foot: what it is in the terminal, then why not here
    await user.hover(entry);
    expect(rows.querySelector(".menu-foot")?.textContent).toBe(`${row.tip} This page is the app in a browser already. This entry is the terminal's.`);
    // chosen all the same, it calls nothing and starts nothing
    const before = server.calls.length;
    await user.click(entry);
    expect(server.calls.length).toBe(before);
  });

  it("does what a key of the table says, in the view it says it for", async () => {
    const user = await open();
    await user.keyboard("t");
    expect(sets()).toEqual([{ values: { [SETTING.sampling_temperature]: 0.8 }, scope: "session" }]);
    expect(await screen.findByText("Temperature = 0.8")).toBeTruthy();
    expect(screen.getByRole("spinbutton", { name: "Temperature" }).textContent).toBe("◂temp0.8▸");
    await user.keyboard("T");
    expect(sets()[1]).toEqual({ values: { [SETTING.sampling_temperature]: 0.7 }, scope: "session" });

    await user.keyboard("2");
    expect(screen.getByRole("tab", { selected: true }).textContent).toContain("2Arena");
    expect(location.hash).toBe("#/arena");
    expect(screen.getByRole("button", { name: /Run all$/ })).toBeTruthy();
    expect(within(screen.getByRole("menubar")).getAllByRole("menuitem")[3]?.textContent).toBe("Arena");

    // a key of another view does nothing here
    const before = server.calls.length;
    await user.keyboard("6");
    await user.keyboard("t");
    expect(server.calls.slice(before).filter((c) => c.op === OP.settings_set && "values" in c.arguments)).toEqual([]);
    // Enter runs the view in front: the playground asks the core for its plan, and this
    // server has none to give (a run to its end is views/run-views.test.tsx)
    await user.keyboard("1{Enter}");
    expect(await screen.findByText("× failed: the plan names no side to run")).toBeTruthy();
  });

  it("opens each workspace of the page by the key it shows, a key nothing else in any view has", async () => {
    const user = await open();
    const webViews = listWebViews();
    const keys = webViews.map((v) => v.key);
    expect(webViews.find((v) => v.id === "artifacts")?.key).toBe("Alt-A");
    expect(keys.every(Boolean)).toBe(true);
    expect(new Set([...keys, ...d.views.map((v) => v.key)]).size).toBe(keys.length + d.views.length);
    for (const key of keys) {
      expect(isClaimed(key)).toBe(false);
      for (const on of ["mac", "other"] as const) {
        expect(isBrowsers(key, on)).toBe(false);
        for (const v of d.views) expect(bindingOf(d, v.id, key, on), `${key} in ${v.id} on ${on}`).toBeNull();
      }
    }
    // the op browser of the Lab and the groups of Settings take every bare letter as a filter
    expect(isTyped("Alt-A")).toBe(false);

    for (const from of [VIEW.playground, VIEW.arena, VIEW.lab, VIEW.settings]) {
      act(() => setView(from));
      await screen.findByRole("tab", { selected: true, name: new RegExp(viewDef(d, from).name) });
      await user.keyboard("{Alt>}a{/Alt}");
      expect(ui.get().webTab, `from ${from}`).toBe("artifacts");
    }
    expect(screen.getByRole("button", { name: /Artifacts/, pressed: true }).textContent).toContain("Alt-A");
    expect(location.hash).toBe("#/artifacts");
    // from one workspace to another, and back to a view of the table
    await user.keyboard("8");
    expect(ui.get().webTab).toBe("cluster");
    await user.keyboard("{Alt>}a{/Alt}");
    expect(ui.get().webTab).toBe("artifacts");
    await user.keyboard("1");
    expect(ui.get().webTab).toBeNull();

    // in a text box the chord is the box's: it types a letter on a Mac
    (await screen.findByRole("textbox", { name: "Prompt" })).focus();
    await user.keyboard("{Alt>}a{/Alt}");
    expect(ui.get().webTab).toBeNull();
    await user.keyboard("{Escape}");

    // the key reference lists them after the table's
    act(() => openDialog({ builtin: "keys" }));
    const rows = Array.from(screen.getByRole("dialog", { name: "All keys" }).querySelectorAll("dt.mono")).map((t) => `${t.textContent} ${t.nextElementSibling?.textContent}`);
    expect(rows.slice(-webViews.length)).toEqual(webViews.map((v) => `${v.key} ${v.title}`));
  });

  it("steps a control of the strip by its setting and stops at the limit", async () => {
    const user = await open();
    const temperature = () => screen.getByRole("spinbutton", { name: "Temperature" });
    const more = () => within(temperature()).getByRole("button", { name: "more", hidden: true });
    for (let i = 0; i < 13; i++) await user.click(more());
    expect(temperature().textContent).toBe("◂temp2▸");
    expect(disabled(more())).toBe(true);
    const sent = sets().length;
    temperature().focus();
    await user.keyboard("{ArrowUp}");
    expect(sets().length).toBe(sent);
    expect(await screen.findByText("Temperature is at its limit: 2")).toBeTruthy();
    await user.keyboard("{ArrowDown}");
    expect(temperature().textContent).toBe("◂temp1.9▸");
    // a switch flips, and the page draws what it means
    await user.click(screen.getByRole("switch", { name: "Colour tokens by log-prob" }));
    expect(sets().at(-1)).toEqual({ values: { [SETTING.tui_heat]: true }, scope: "session" });
    expect(document.documentElement.dataset.heat).toBe("on");
  });

  it("walks the themes: each is shown as it is reached, Enter keeps one, Esc goes back", async () => {
    const user = await open();
    expect(document.documentElement.dataset.theme).toBe("tokyo-night");
    await user.keyboard("{F1}{ArrowLeft}");
    expect(screen.getByRole("menu", { name: "View" })).toBeTruthy();
    await user.click(screen.getByText("Theme"));
    expect(entryLabels()).toEqual(d.themes.themes.map((t) => t.label));
    await user.keyboard("{ArrowDown}{ArrowDown}");
    expect(document.documentElement.dataset.theme).toBe("minimal");
    expect(document.querySelector(".menu-foot")?.textContent).toBe(d.themes.themes[14]?.description);
    // Esc: back to the View menu, and the theme in force again
    await user.keyboard("{Escape}");
    expect(document.documentElement.dataset.theme).toBe("tokyo-night");
    expect(screen.getByRole("menu", { name: "View" })).toBeTruthy();
    await user.click(screen.getByText("Theme"));
    await user.keyboard("{ArrowDown}{Enter}");
    expect(sets().at(-1)).toEqual({ values: { [SETTING.display_theme]: "rose-pine" }, scope: "session" });
    await screen.findByText("Theme = Rose Pine");
    await user.keyboard("{Escape}{Escape}");
    expect(screen.queryByRole("menu")).toBeNull();
    expect(document.documentElement.dataset.theme).toBe("rose-pine");
  });

  it("gives a dialog the keyboard and gives it back where it was", async () => {
    const user = await open();
    const pane = document.activeElement as HTMLElement;
    expect(pane.getAttribute("data-pane")).toBe("normal");
    await user.keyboard(" ");
    const dialog = screen.getByRole("dialog", { name: "Model actions" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(dialog.contains(document.activeElement)).toBe(true);
    const labels = within(dialog).getAllByRole("button").map((b) => b.textContent);
    expect(labels).toEqual(["1Run here", "2Add to arena", "3Open in chat", "4Show config", "EscCancel"]);
    // Tab does not leave it: it walks the choices
    await user.tab();
    await user.tab();
    expect(dialog.contains(document.activeElement)).toBe(true);
    expect(within(dialog).getAllByRole("button").map((b) => b.dataset.active)).toEqual(["false", "false", "true", "false", "false"]);
    // a key of the page does nothing while it is open
    await user.keyboard("t");
    expect(sets()).toEqual([]);
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(pane);

    // a choice's key picks it: the config of the highlighted model, from the core
    await user.keyboard(" 4");
    const config = await screen.findByRole("dialog", { name: "Config" });
    expect(server.calls.at(-1)).toEqual({ op: OP.model_info, arguments: { model: "tiny-dense", weights: false } });
    expect(config.textContent).toContain('"n_layers": 4');
  });

  it("explains what has the keyboard, and lists every key the second time", async () => {
    const user = await open();
    await user.keyboard("?");
    expect(screen.getByRole("tooltip").querySelector("h3")?.textContent).toBe("Models");
    await user.keyboard("?");
    expect(screen.queryByRole("tooltip")).toBeNull();
    const keys = screen.getByRole("dialog", { name: "All keys" });
    expect(keys.querySelector("dt.head")?.textContent).toBe("Playground");
    expect(keys.textContent).toContain(d.actions.find((a) => a.help)?.help);
    await user.keyboard("{Escape}");

    // a control says its value, its range, its keys and where its default is
    screen.getByRole("spinbutton", { name: "Temperature" }).focus();
    await user.keyboard("{F9}");
    const tip = screen.getByRole("tooltip");
    expect(tip.querySelector("h3")?.textContent).toBe("Temperature");
    expect(Array.from(tip.querySelectorAll("dt")).map((t) => t.textContent)).toEqual(["now", "range", "key", "mouse", "default"]);
    expect(tip.textContent).toContain("Settings, Sampling, Temperature");
  });

  it("asks before it stops the server, and stops it only on the answer", async () => {
    const user = await open();
    await user.keyboard("{F1}{ArrowRight}{ArrowRight}{ArrowRight}");
    await user.click(within(screen.getByRole("menu", { name: "Help" })).getByText("Quit"));
    const dialog = screen.getByRole("dialog", { name: "Stop the server" });
    await user.keyboard("{Escape}");
    expect(quit).not.toHaveBeenCalled();
    expect(dialog.isConnected).toBe(false);
    await user.keyboard("{F1}{ArrowRight}{ArrowRight}{ArrowRight}");
    await user.click(within(screen.getByRole("menu", { name: "Help" })).getByText("Quit"));
    await user.keyboard("1");
    expect(quit).toHaveBeenCalledTimes(1);
  });

  it("keeps markup in a model's name, a note and a message as text", async () => {
    // (in parts: the scan of the page's source refuses a tag or an address written out, here too)
    const lt = "<";
    const hostile = `${lt}img ${"sr"}c=x onerror="document.title=1">${lt}script>document.title=2${lt}/script>`;
    server.models.models[0] = { ...server.models.models[0]!, display_name: hostile, notes: `notes ${hostile}`, id: "tiny-dense" };
    const user = await open();
    status(`said ${hostile}`, "error");
    expect(await screen.findByText(`× said ${hostile}`)).toBeTruthy();
    expect(screen.getAllByText(hostile).length).toBeGreaterThan(0);
    expect(screen.getByText(`notes ${hostile}`)).toBeTruthy();
    await user.keyboard("?");
    await user.keyboard(" ");
    expect(screen.getByRole("dialog", { name: "Model actions" }).textContent).toContain(hostile);
    expect(document.querySelector("img, script:not([src]), [onerror]")).toBeNull();
    expect(document.title).not.toMatch(/[12]/);
  });

  it("opens on the view the address names, and says why when the server cannot be read", async () => {
    history.replaceState(null, "", "#/eval");
    await open();
    expect(screen.getByRole("tab", { selected: true }).textContent).toContain("4Eval");
    expect(screen.getByRole("button", { name: /Run eval$/ })).toBeTruthy();
    cleanup();

    ui.set({ ...ui.get(), ready: false });
    vi.mocked(call).mockRejectedValue(new Error("the server does not answer"));
    render(<App />);
    expect((await screen.findByText(/could not start this page: the server does not answer/)).className).toContain("error");
  });
});
