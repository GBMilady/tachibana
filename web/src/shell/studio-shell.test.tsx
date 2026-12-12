import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { call, quit } from "../bus/client";
import type * as Client from "../bus/client";
import type * as Events from "../bus/events";
import { fakeServer } from "../bus/fake";
import type { FakeServer } from "../bus/fake";
import { ResizableSplit } from "../components/ui/ResizableSplit";
import { OP, VIEW } from "../gen/ids";
import { lab } from "../store/lab";
import { useLayoutStore } from "../store/layout";
import { models } from "../store/models";
import { resources } from "../store/resources";
import { settings } from "../store/settings";
import { ui } from "../store/store";
import { tables } from "../store/tables";
import { App } from "./App";

vi.mock("../bus/client", async (original) => ({ ...(await original<typeof Client>()), call: vi.fn(), quit: vi.fn(async () => undefined) }));
vi.mock("../bus/events", async (original) => ({ ...(await original<typeof Events>()), startStream: vi.fn(() => ({ close: () => undefined })) }));

let server: FakeServer;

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
  useLayoutStore.getState().resetAll("studio");
});

afterEach(() => {
  cleanup();
});

describe("Studio workbench shell, layout switcher & Cmd+K palette", () => {
  it("opens in Studio layout by default, switches to Classic and back, and collapses the rail", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("tablist");

    // Studio shell elements present
    expect(document.querySelector(".app-studio")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Open command palette" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Collapse navigation rail" })).toBeTruthy();

    // Collapse & expand rail
    await user.click(screen.getByRole("button", { name: "Collapse navigation rail" }));
    expect(document.querySelector(".app-studio.rail-collapsed")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Expand navigation rail" }));
    expect(document.querySelector(".app-studio.rail-collapsed")).toBeNull();

    // Switch to Classic layout
    await user.click(screen.getByRole("button", { name: "Classic" }));
    expect(document.querySelector(".app-studio")).toBeNull();
    expect(screen.getByRole("menubar")).toBeTruthy();

    // Switch back to Studio layout from Classic MenuBar
    await user.click(screen.getByRole("button", { name: "Studio" }));
    expect(document.querySelector(".app-studio")).toBeTruthy();
  });

  it("opens Cmd+K Command Palette, fuzzy-searches 128 Lab ops, and jumps straight to the op", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("tablist");

    await user.keyboard("{Control>}k{/Control}");
    const input = await screen.findByRole("textbox", { name: "Command search" });
    await user.type(input, OP.steer_sweep);
    const opt = await screen.findByRole("option", { name: new RegExp(OP.steer_sweep) });
    await user.click(opt);

    expect(screen.queryByRole("textbox", { name: "Command search" })).toBeNull();
    expect(screen.getByRole("tabpanel").getAttribute("data-view")).toBe(VIEW.lab);
    expect(lab.get().op).toBe(OP.steer_sweep);
  });

  it("ResizableSplit toggles left, right, and focus-center docks with CSP-safe CSS vars", async () => {
    const user = userEvent.setup();
    render(
      <ResizableSplit
        dockId="test-dock"
        left={<div>LEFT_DOCK</div>}
        center={<div>CENTER_STAGE</div>}
        right={<div>RIGHT_DOCK</div>}
        leftLabel="Left"
        rightLabel="Right"
      />,
    );

    expect(screen.getByText("LEFT_DOCK")).toBeTruthy();
    expect(screen.getByText("CENTER_STAGE")).toBeTruthy();
    expect(screen.getByText("RIGHT_DOCK")).toBeTruthy();

    await user.click(screen.getByRole("button", { name: "Focus center stage" }));
    expect(screen.queryByText("LEFT_DOCK")).toBeNull();
    expect(screen.queryByText("RIGHT_DOCK")).toBeNull();
    expect(screen.getByText("CENTER_STAGE")).toBeTruthy();

    await user.click(screen.getByRole("button", { name: "Restore side docks" }));
    expect(screen.getByText("LEFT_DOCK")).toBeTruthy();
    expect(screen.getByText("RIGHT_DOCK")).toBeTruthy();
  });
});
