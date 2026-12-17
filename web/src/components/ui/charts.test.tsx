import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SectionView } from "../../lab/Sections";
import type { SectionUi } from "../../lab/Sections";
import type { HeatmapSection, ScatterSection } from "../../types/lab";
import { canUseCanvas, EChartCanvas, readChartTheme } from "./EChartCanvas";
import { HorizontalBarChart, LineChart } from "./MetricChart";

afterEach(() => {
  cleanup();
  document.documentElement.style.removeProperty("--accent");
  document.documentElement.style.removeProperty("--surface");
});

function makeUi(part: Partial<SectionUi> = {}): SectionUi {
  return {
    row: 0,
    col: 0,
    heat: [-0.7, -2.3, -4.6],
    onMove: vi.fn(),
    onOpen: vi.fn(),
    onSort: vi.fn(),
    onMode: vi.fn(),
    ...part,
  };
}

describe("EChartCanvas & scientific MetricChart primitives", () => {
  it("detects missing Canvas 2D cleanly in jsdom and renders fallback with zero console errors", () => {
    const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    expect(canUseCanvas()).toBe(false);

    render(
      <EChartCanvas
        buildOption={() => ({ series: [] })}
        height={160}
        ariaLabel="Fallback chart"
        fallback={<div data-testid="chart-fallback">svg-fallback</div>}
      />,
    );

    expect(screen.getByTestId("chart-fallback").textContent).toBe("svg-fallback");
    expect(errSpy).not.toHaveBeenCalled();
    errSpy.mockRestore();
  });

  it("reads active CSS custom properties from documentElement into ChartTheme", () => {
    document.documentElement.style.setProperty("--accent", "rgb(10, 20, 30)");
    document.documentElement.style.setProperty("--surface", "rgb(1, 2, 3)");
    const theme = readChartTheme();
    expect(theme.accent).toBe("rgb(10, 20, 30)");
    expect(theme.surface).toBe("rgb(1, 2, 3)");
    expect(theme.roleColor("accent")).toBe("rgb(10, 20, 30)");
  });

  it("renders LineChart with multi-series legend, hover tooltip, point click, and Linear/Log Y toggle", async () => {
    const user = userEvent.setup();
    const onPointClick = vi.fn();

    const { container } = render(
      <LineChart
        title="KL Divergence Sweep"
        xLabel="dose"
        yLabel="KL"
        onPointClick={onPointClick}
        series={[
          {
            id: "fp32",
            label: "FP32",
            tone: "fp32",
            points: [
              { x: 0, y: 0.0, label: "base" },
              { x: 0.5, y: 0.08 },
              { x: 1.0, y: 0.42, label: "peak" },
            ],
          },
          {
            id: "n64",
            label: "N64-QAT",
            tone: "n64",
            points: [
              { x: 0, y: 0.0 },
              { x: 0.5, y: 0.11 },
              { x: 1.0, y: 0.55 },
            ],
          },
        ]}
      />,
    );

    const fig = container.querySelector("figure.mchart");
    expect(fig?.getAttribute("data-scale")).toBe("linear");
    expect(container.querySelectorAll(".mchart-leg-item").length).toBe(2);

    const hits = container.querySelectorAll(".mchart-hit");
    expect(hits.length).toBe(3);
    fireEvent.mouseEnter(hits[2]!);
    expect(container.querySelector(".mchart-tip")?.textContent).toContain("0.420");
    expect(container.querySelector(".mchart-tip")?.textContent).toContain("0.550");

    fireEvent.click(hits[2]!);
    expect(onPointClick).toHaveBeenCalledWith({ seriesId: "fp32", x: 1, y: 0.42, label: "peak" });

    // Toggle Linear -> Log Y scale cleanly (including y=0 points without NaN geometry)
    const logBtn = screen.getByRole("button", { name: "Toggle logarithmic Y scale" });
    expect(logBtn.getAttribute("aria-pressed")).toBe("false");
    expect(logBtn.textContent).toBe("Lin Y");

    await user.click(logBtn);
    expect(logBtn.getAttribute("aria-pressed")).toBe("true");
    expect(logBtn.textContent).toBe("Log Y");
    expect(fig?.getAttribute("data-scale")).toBe("log");

    const paths = Array.from(container.querySelectorAll("path.mchart-line")).map((p) => p.getAttribute("d") ?? "");
    expect(paths.length).toBe(2);
    for (const d of paths) {
      expect(d).not.toContain("NaN");
      expect(d).not.toContain("Infinity");
    }
  });

  it("disables Log Y toggle when no positive values exist and returns null on empty series", () => {
    const { container, rerender } = render(
      <LineChart
        title="Zero Series"
        series={[{ id: "z", label: "Zero", tone: "muted" as "accent", points: [{ x: 0, y: 0 }, { x: 1, y: -1 }] }]}
      />,
    );
    const logBtn = screen.getByRole("button", { name: "Toggle logarithmic Y scale" });
    expect((logBtn as HTMLButtonElement).disabled).toBe(true);

    rerender(<LineChart title="Empty" series={[{ id: "e", label: "Empty", tone: "accent", points: [] }]} />);
    expect(container.querySelector("figure.mchart")).toBeNull();
  });

  it("renders HorizontalBarChart with best-bar highlight, unit formatting, and bar click", () => {
    const onBarClick = vi.fn();
    const { container, rerender } = render(
      <HorizontalBarChart
        title="Perplexity"
        unit=" ppl"
        lowerIsBetter
        formatValue={(v) => v.toFixed(2)}
        onBarClick={onBarClick}
        items={[
          { id: "m1", label: "tiny-dense FP32", value: 12.34, tone: "fp32" },
          { id: "m2", label: "tiny-dense N64", value: 10.12, tone: "n64" },
        ]}
      />,
    );

    const bestBars = container.querySelectorAll(".mchart-bar-fill.best");
    expect(bestBars.length).toBe(1);
    expect(container.textContent).toContain("10.12 ppl");
    expect(container.textContent).toContain("lower is better");

    const rows = container.querySelectorAll(".mchart-bar-row");
    fireEvent.click(rows[1]!);
    expect(onBarClick).toHaveBeenCalledWith(expect.objectContaining({ id: "m2", value: 10.12 }));

    rerender(<HorizontalBarChart title="Empty" items={[]} />);
    expect(container.querySelector("figure.mchart")).toBeNull();
  });

  it("supports Grid | Canvas toggle on Heatmap and Canvas | SVG toggle on Scatter with safe jsdom fallback", async () => {
    const user = userEvent.setup();
    const heatmap: HeatmapSection = {
      kind: "heatmap",
      title: "attention",
      header: [],
      footer: [],
      rows: ["L0", "L1"],
      cols: ["H0", "H1"],
      cells: [
        [{ v: 0.1, text: "0.10" }, { v: 0.9, text: "0.90" }],
        [{ v: 0.4, text: "0.40" }, { v: 0.2, text: "0.20" }],
      ],
      scale: { min: 0.1, max: 0.9, diverging: false },
    };

    render(<SectionView section={heatmap} ui={makeUi()} />);
    const gridBtn = screen.getByRole("button", { name: "Grid" });
    const canvasBtn = screen.getByRole("button", { name: "Canvas" });
    expect(gridBtn.getAttribute("aria-pressed")).toBe("true");
    expect(canvasBtn.getAttribute("aria-pressed")).toBe("false");

    await user.click(canvasBtn);
    expect(canvasBtn.getAttribute("aria-pressed")).toBe("true");
    // In jsdom, Canvas degrades cleanly to the accessible grid fallback
    expect(screen.getByRole("grid", { name: "attention" })).toBeTruthy();

    cleanup();
    const scatter: ScatterSection = {
      kind: "scatter",
      title: "latent",
      header: [],
      footer: [],
      points: [
        { x: 0, y: 1, groups: ["a"], label: "tok0" },
        { x: 1, y: 2, groups: ["b"], label: "tok1" },
      ],
      by: ["class"],
      groups: [["a", "b"]],
      mode: 0,
      roles: ["bar", "n64"],
      bounds: { x0: -0.2, x1: 1.2, y0: 0.8, y1: 2.2 },
    };

    const { container } = render(<SectionView section={scatter} ui={makeUi()} />);
    const svgBtn = screen.getByRole("button", { name: "SVG" });
    const scatterCanvasBtn = screen.getByRole("button", { name: "Canvas" });
    expect(svgBtn.getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector("svg.scatter")).toBeTruthy();

    await user.click(scatterCanvasBtn);
    expect(scatterCanvasBtn.getAttribute("aria-pressed")).toBe("true");
    // In jsdom, Canvas degrades cleanly to the SVG fallback
    expect(container.querySelector("svg.scatter")).toBeTruthy();
  });
});
