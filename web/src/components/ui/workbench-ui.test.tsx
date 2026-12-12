import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CodeEditor } from "./CodeEditor";
import { HorizontalBarChart, LineChart } from "./MetricChart";
import { ScrollCue } from "./ScrollCue";

afterEach(cleanup);

describe("CodeEditor & MetricChart workbench primitives", () => {
  it("highlights TachibanaScript keywords, functions, numbers, strings, comments and triggers Shift+Enter", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    const onRun = vi.fn();
    const code = '# probe\nlet x = op("trace_flow", { steps: 12 })\nemit(x)';
    render(<CodeEditor value={code} onChange={onChange} onRunShortcut={onRun} ariaLabel="Script cell" />);

    expect(document.querySelectorAll(".codeed-ln").length).toBe(3);
    expect(document.querySelector(".tok-comment")?.textContent).toBe("# probe");
    expect(document.querySelector(".tok-kw")?.textContent).toBe("let");
    expect(document.querySelector(".tok-str")?.textContent).toBe('"trace_flow"');
    expect(document.querySelector(".tok-num")?.textContent).toBe("12");

    const box = screen.getByRole("textbox", { name: "Script cell" });
    box.focus();
    await user.keyboard("{Shift>}{Enter}{/Shift}");
    expect(onRun).toHaveBeenCalledTimes(1);
  });

  it("renders interactive SVG LineChart with hover readout and HorizontalBarChart", () => {
    render(
      <>
        <LineChart
          title="Dose Sweep"
          series={[
            {
              id: "kl",
              label: "KL",
              tone: "warn",
              points: [
                { x: 0, y: 0.0, label: "base" },
                { x: 1, y: 0.42, label: "steered" },
              ],
            },
          ]}
        />
        <HorizontalBarChart
          title="CE Comparison"
          lowerIsBetter
          items={[
            { id: "a", label: "Model A · N64-QAT", value: 2.15, tone: "n64" },
            { id: "b", label: "Model B · FP32", value: 2.45, tone: "fp32" },
          ]}
        />
      </>,
    );

    const hits = document.querySelectorAll(".mchart-hit");
    expect(hits.length).toBe(2);
    fireEvent.mouseEnter(hits[1]!);
    expect(document.querySelector(".mchart-tip")?.textContent).toContain("0.420");
    expect(document.querySelectorAll(".mchart-bar-fill.best").length).toBe(1);
  });

  it("renders ScrollCue wrapper with horizontal track and clean data attributes", () => {
    render(
      <ScrollCue trackClassName="sample-track" role="toolbar" ariaLabel="Sample strip">
        <button type="button">A</button>
        <button type="button">B</button>
      </ScrollCue>,
    );
    const wrap = document.querySelector(".scroll-cue-wrap");
    expect(wrap?.getAttribute("data-can-left")).toBe("false");
    expect(wrap?.getAttribute("data-can-right")).toBe("false");
    expect(screen.getByRole("toolbar", { name: "Sample strip" })).toBeTruthy();
  });
});
