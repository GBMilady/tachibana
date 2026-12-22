import { useState } from "react";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { useLayoutStore } from "../../store/layout";
import {
  UiButton,
  UiPopover,
  UiRadixSelect,
  UiSlider,
  UiSwitch,
  UiTabs,
} from "./primitives";
import { ResizableSplit } from "./ResizableSplit";

beforeAll(() => {
  if (!Element.prototype.hasPointerCapture) {
    Element.prototype.hasPointerCapture = () => false;
  }
  if (!Element.prototype.setPointerCapture) {
    Element.prototype.setPointerCapture = () => undefined;
  }
  if (!Element.prototype.releasePointerCapture) {
    Element.prototype.releasePointerCapture = () => undefined;
  }
  if (!Element.prototype.scrollIntoView) {
    Element.prototype.scrollIntoView = () => undefined;
  }
});

const originalResizeObserver = window.ResizeObserver;

beforeEach(() => {
  localStorage.clear();
  useLayoutStore.getState().resetAll("studio");
});

afterEach(() => {
  cleanup();
  Object.defineProperty(window, "ResizeObserver", {
    configurable: true,
    writable: true,
    value: originalResizeObserver,
  });
});

function installMockResizeObserver(initialWidth: number): { triggerWidth: (w: number) => void } {
  const callbacks: ResizeObserverCallback[] = [];
  const targets: Element[] = [];

  class MockResizeObserver implements ResizeObserver {
    private cb: ResizeObserverCallback;
    constructor(cb: ResizeObserverCallback) {
      this.cb = cb;
      callbacks.push(cb);
    }
    observe(target: Element): void {
      targets.push(target);
      this.cb(
        [
          {
            target,
            contentRect: { width: initialWidth, height: 800 } as DOMRectReadOnly,
            borderBoxSize: [{ inlineSize: initialWidth, blockSize: 800 }],
            contentBoxSize: [{ inlineSize: initialWidth, blockSize: 800 }],
            devicePixelContentBoxSize: [{ inlineSize: initialWidth, blockSize: 800 }],
          } as ResizeObserverEntry,
        ],
        this,
      );
    }
    unobserve(): void {
      // no-op
    }
    disconnect(): void {
      // no-op
    }
  }

  Object.defineProperty(window, "ResizeObserver", {
    configurable: true,
    writable: true,
    value: MockResizeObserver,
  });

  return {
    triggerWidth(w: number) {
      act(() => {
        for (const cb of callbacks) {
          const entries = targets.map(
            (target) =>
              ({
                target,
                contentRect: { width: w, height: 800 } as DOMRectReadOnly,
                borderBoxSize: [{ inlineSize: w, blockSize: 800 }],
                contentBoxSize: [{ inlineSize: w, blockSize: 800 }],
                devicePixelContentBoxSize: [{ inlineSize: w, blockSize: 800 }],
              }) as ResizeObserverEntry,
          );
          cb(entries, {} as ResizeObserver);
        }
      });
    },
  };
}

describe("Themed Radix UI Primitives", () => {
  beforeEach(() => {
    installMockResizeObserver(1200);
  });

  it("UiRadixSelect renders trigger, opens portal listbox, and selects an option (including empty value)", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();

    function Harness() {
      const [val, setVal] = useState("n64");
      return (
        <UiRadixSelect
          ariaLabel="Precision"
          value={val}
          onValueChange={(next) => {
            setVal(next);
            onChange(next);
          }}
          options={[
            { value: "", label: "All precisions" },
            { value: "n64", label: "N64-QAT" },
            { value: "fp32", label: "FP32" },
          ]}
        />
      );
    }

    render(<Harness />);
    const trigger = screen.getByRole("combobox", { name: "Precision" });
    expect(trigger.textContent).toContain("N64-QAT");

    await user.click(trigger);
    const fpOption = await screen.findByRole("option", { name: "FP32" });
    await user.click(fpOption);
    expect(onChange).toHaveBeenCalledWith("fp32");
    expect(trigger.textContent).toContain("FP32");

    await user.click(trigger);
    const emptyOption = await screen.findByRole("option", { name: "All precisions" });
    await user.click(emptyOption);
    expect(onChange).toHaveBeenCalledWith("");
    expect(trigger.textContent).toContain("All precisions");
  });

  it("UiPopover opens non-modal content on click and dismisses with Escape", async () => {
    const user = userEvent.setup();
    render(
      <UiPopover ariaLabel="Display settings" trigger={<UiButton size="sm">Options</UiButton>}>
        <div>POPOVER_BODY</div>
      </UiPopover>,
    );

    expect(screen.queryByText("POPOVER_BODY")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Options" }));
    expect(await screen.findByText("POPOVER_BODY")).toBeTruthy();

    await user.keyboard("{Escape}");
    expect(screen.queryByText("POPOVER_BODY")).toBeNull();
  });

  it("UiTabs renders accessible tablist and switches active tabpanel", async () => {
    const user = userEvent.setup();
    const onTab = vi.fn();
    render(
      <UiTabs
        ariaLabel="Inspector tabs"
        defaultValue="overview"
        onValueChange={onTab}
        items={[
          { value: "overview", label: "Overview", content: <div>OVERVIEW_PANE</div> },
          { value: "raw", label: "Raw JSON", content: <div>RAW_JSON_PANE</div> },
        ]}
      />,
    );

    expect(screen.getByRole("tablist", { name: "Inspector tabs" })).toBeTruthy();
    expect(screen.getByText("OVERVIEW_PANE")).toBeTruthy();

    await user.click(screen.getByRole("tab", { name: "Raw JSON" }));
    expect(onTab).toHaveBeenCalledWith("raw");
    expect(screen.getByText("RAW_JSON_PANE")).toBeTruthy();
  });

  it("UiSwitch toggles checked state via switch click and associated label", async () => {
    const user = userEvent.setup();
    function SwitchHarness() {
      const [checked, setChecked] = useState(false);
      return <UiSwitch checked={checked} onCheckedChange={setChecked} label="Self-signed TLS" />;
    }

    render(<SwitchHarness />);
    const sw = screen.getByRole("switch", { name: "Self-signed TLS" });
    expect(sw.getAttribute("aria-checked")).toBe("false");

    await user.click(sw);
    expect(sw.getAttribute("aria-checked")).toBe("true");

    await user.click(screen.getByText("Self-signed TLS"));
    expect(sw.getAttribute("aria-checked")).toBe("false");
  });

  it("UiSlider exposes range attributes and responds to keyboard arrow steps", async () => {
    const user = userEvent.setup();
    function SliderHarness() {
      const [val, setVal] = useState([12]);
      return <UiSlider ariaLabel="Chart rows" min={4} max={24} step={2} value={val} onValueChange={setVal} />;
    }

    render(<SliderHarness />);
    const thumb = screen.getByRole("slider", { name: "Chart rows" });
    expect(thumb.getAttribute("aria-valuemin")).toBe("4");
    expect(thumb.getAttribute("aria-valuemax")).toBe("24");
    expect(thumb.getAttribute("aria-valuenow")).toBe("12");

    thumb.focus();
    await user.keyboard("{ArrowRight}");
    expect(thumb.getAttribute("aria-valuenow")).toBe("14");
  });
});

describe("ResizableSplit (react-resizable-panels desktop + narrow mobile drawer + fallback)", () => {
  it("uses react-resizable-panels Group/Panel/Separator on desktop when ResizeObserver exists", async () => {
    installMockResizeObserver(1280);
    const user = userEvent.setup();

    const { container } = render(
      <ResizableSplit
        dockId="desktop-dock"
        left={<div>LEFT_PANEL</div>}
        center={<div>CENTER_PANEL</div>}
        right={<div>RIGHT_PANEL</div>}
        leftLabel="Left"
        rightLabel="Right"
      />,
    );

    const root = container.querySelector(".rsplit");
    expect(root?.getAttribute("data-engine")).toBe("panels");
    expect(root?.getAttribute("data-narrow")).toBeNull();
    expect(container.querySelector("[data-group]")).toBeTruthy();
    expect(container.querySelectorAll("[data-panel]").length).toBe(3);
    expect(screen.getAllByRole("separator").length).toBe(2);

    await user.click(screen.getByRole("button", { name: "Hide Left" }));
    expect(screen.queryByText("LEFT_PANEL")).toBeNull();
    expect(container.querySelectorAll("[data-panel]").length).toBe(2);

    await user.click(screen.getByRole("button", { name: "Show Left" }));
    expect(screen.getByText("LEFT_PANEL")).toBeTruthy();
    expect(container.querySelectorAll("[data-panel]").length).toBe(3);
  });

  it("switches to narrow overlay drawer mode below 640px and lets users toggle drawers open", async () => {
    installMockResizeObserver(520);
    const user = userEvent.setup();

    const { container } = render(
      <ResizableSplit
        dockId="narrow-dock"
        left={<div>DRAWER_LEFT</div>}
        center={<div>MOBILE_CENTER</div>}
        right={<div>DRAWER_RIGHT</div>}
        leftLabel="Palette"
        rightLabel="Inspector"
      />,
    );

    const root = container.querySelector(".rsplit");
    expect(root?.getAttribute("data-narrow")).toBe("true");
    expect(root?.getAttribute("data-engine")).toBe("fallback");
    expect(screen.queryByText("DRAWER_LEFT")).toBeNull();
    expect(screen.queryByText("DRAWER_RIGHT")).toBeNull();
    expect(screen.getByText("MOBILE_CENTER")).toBeTruthy();

    await user.click(screen.getByRole("button", { name: "Show Palette" }));
    expect(screen.getByText("DRAWER_LEFT")).toBeTruthy();

    await user.click(screen.getByRole("button", { name: "Show Inspector" }));
    expect(screen.getByText("DRAWER_RIGHT")).toBeTruthy();
  });

  it("opens one panel at a time where both leave the center less than it asks for, and both where they fit", async () => {
    const user = userEvent.setup();
    function Stage() {
      const [open, setOpen] = useState<"left" | "right" | "none" | null>(null);
      return (
        <ResizableSplit
          dockId="solo-dock"
          left={<div>SOLO_LEFT</div>}
          center={<button onClick={() => setOpen("right")}>pick</button>}
          right={<div>SOLO_RIGHT</div>}
          minLeft={210}
          minRight={260}
          minCenter={520}
          leftLabel="Palette"
          rightLabel="Inspector"
          solo={{ open, onOpen: setOpen }}
        />
      );
    }

    // 210 + 260 + 520 = 990: one pixel short
    installMockResizeObserver(989);
    const first = render(<Stage />);
    expect(screen.getByText("SOLO_LEFT")).toBeTruthy();
    expect(screen.queryByText("SOLO_RIGHT")).toBeNull();
    await user.click(screen.getByRole("button", { name: "pick" }));
    expect(screen.queryByText("SOLO_LEFT")).toBeNull();
    expect(screen.getByText("SOLO_RIGHT")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Show Palette" }));
    expect(screen.getByText("SOLO_LEFT")).toBeTruthy();
    expect(screen.queryByText("SOLO_RIGHT")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Hide Palette" }));
    expect(screen.queryByText("SOLO_LEFT")).toBeNull();
    // what a crowded window did is not what the user did with the panels in a wide one
    expect(useLayoutStore.getState().docks["solo-dock"]).toBeUndefined();
    first.unmount();

    installMockResizeObserver(990);
    const { container } = render(<Stage />);
    expect(screen.getByText("SOLO_LEFT")).toBeTruthy();
    expect(screen.getByText("SOLO_RIGHT")).toBeTruthy();
    // the panels give way to the center, down to their own least width
    const split = container.querySelector<HTMLElement>(".rsplit")!;
    expect(split.style.getPropertyValue("--split-left")).toBe("210px");
    expect(split.style.getPropertyValue("--split-right")).toBe("260px");
  });

  it("falls back cleanly when ResizeObserver is unavailable and supports keyboard sash resize", () => {
    Object.defineProperty(window, "ResizeObserver", {
      configurable: true,
      writable: true,
      value: undefined,
    });

    const { container } = render(
      <ResizableSplit
        dockId="fallback-dock"
        defaultLeft={300}
        left={<div>FALLBACK_LEFT</div>}
        center={<div>FALLBACK_CENTER</div>}
        leftLabel="Nav"
      />,
    );

    expect(container.querySelector(".rsplit")?.getAttribute("data-engine")).toBe("fallback");
    const sash = screen.getByRole("separator", { name: "Resize Nav" });
    fireEvent.keyDown(sash, { key: "ArrowRight" });
    expect(useLayoutStore.getState().docks["fallback-dock"]?.left).toBe(316);

    fireEvent.doubleClick(sash);
    expect(useLayoutStore.getState().docks["fallback-dock"]?.left).toBe(300);
  });
});
