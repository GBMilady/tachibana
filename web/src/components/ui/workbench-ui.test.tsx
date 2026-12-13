import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CompletionContext } from "@codemirror/autocomplete";
import { EditorState } from "@codemirror/state";
import describeJson from "../../fixtures/describe.json";
import { OP } from "../../gen/ids";
import { buildShareableUrl, formatDeepLink, parseDeepLink } from "../../shell/router";
import { tables } from "../../store/tables";
import type { Describe } from "../../types/common";
import { CodeEditor, FallbackCodeEditor } from "./CodeEditor";
import CodeMirrorEditor, { tachibanaCompletions } from "./CodeMirrorEditor";
import { DataTable } from "./DataTable";
import type { DataTableColumn } from "./DataTable";
import { HorizontalBarChart, LineChart } from "./MetricChart";
import { ScrollCue } from "./ScrollCue";

afterEach(cleanup);

describe("CodeEditor & MetricChart workbench primitives", () => {
  it("highlights TachibanaScript keywords, functions, numbers, strings, comments in FallbackCodeEditor and triggers Shift+Enter", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    const onRun = vi.fn();
    const code = '# probe\nlet x = op("trace_flow", { steps: 12 })\nemit(x)';
    render(<FallbackCodeEditor value={code} onChange={onChange} onRunShortcut={onRun} ariaLabel="Script cell" />);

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

  it("mounts lazy CodeMirror 6 editor with line numbers and supplies live @op autocomplete from the registry", async () => {
    const describeFixture = describeJson as unknown as Describe;
    tables.set(describeFixture);
    const onChange = vi.fn();
    const onRun = vi.fn();
    render(
      <CodeEditor
        value={'# cell\nlet r = @tokenize(text: "hi")\nemit(r)'}
        onChange={onChange}
        onRunShortcut={onRun}
        ariaLabel="CM6 cell"
      />,
    );

    await waitFor(() => {
      expect(document.querySelector('[data-editor="codemirror"]')).toBeTruthy();
    });
    expect(document.querySelector(".cm-editor")).toBeTruthy();

    // Direct test of the live @op autocomplete source against the full describe fixture
    const doc = "let res = @tok";
    const state = EditorState.create({ doc });
    const ctx = new CompletionContext(state, doc.length, false);
    const result = tachibanaCompletions(ctx);
    expect(result).not.toBeNull();
    expect(result?.from).toBe(10);
    expect(result?.options.some((o) => o.label === "@tokenize")).toBe(true);
    expect(result?.options.length).toBe(describeFixture.ops.length);
  });

  it("CodeMirrorEditor supports JSON language mode cleanly", () => {
    const onChange = vi.fn();
    render(<CodeMirrorEditor value='{"ok": true}' onChange={onChange} language="json" ariaLabel="JSON editor" />);
    const root = document.querySelector('[data-editor="codemirror"]');
    expect(root?.getAttribute("data-lang")).toBe("json");
    expect(document.querySelector(".cm-content")?.textContent).toContain('"ok": true');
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

  it("DataTable sorts and filters rows using TanStack Table", async () => {
    const user = userEvent.setup();
    interface Row { id: string; op: string; ms: number }
    const rows: Row[] = [
      { id: "1", op: OP.tokenize, ms: 42 },
      { id: "2", op: OP.score, ms: 12 },
      { id: "3", op: OP.trace_flow, ms: 99 },
    ];
    const cols: DataTableColumn<Row>[] = [
      { accessorKey: "op", header: "Op" },
      { accessorKey: "ms", header: "Latency" },
    ];
    render(
      <DataTable
        data={rows}
        columns={cols}
        searchPlaceholder="Filter ops…"
        ariaLabel="Ops table"
        getRowId={(r) => r.id}
      />,
    );

    expect(screen.getByText("3 rows")).toBeTruthy();
    // Numeric columns default to descending on first click, ascending on second click
    await user.click(screen.getByText("Latency"));
    expect(Array.from(document.querySelectorAll("tbody tr td:first-child")).map((td) => td.textContent)).toEqual([
      OP.trace_flow,
      OP.tokenize,
      OP.score,
    ]);
    await user.click(screen.getByText("Latency"));
    expect(Array.from(document.querySelectorAll("tbody tr td:first-child")).map((td) => td.textContent)).toEqual([
      OP.score,
      OP.tokenize,
      OP.trace_flow,
    ]);

    const search = screen.getByRole("searchbox", { name: "Filter ops…" });
    await user.type(search, "trace");
    expect(screen.getByText("1 / 3 rows")).toBeTruthy();
  });

  it("parses and formats TanStack Router hash deep-links cleanly", () => {
    const parsed = parseDeepLink(`#/lab?tab=compositor&op=${OP.trace_flow}`);
    expect(parsed.route).toBe("lab");
    expect(parsed.params).toEqual({ tab: "compositor", op: OP.trace_flow });

    expect(formatDeepLink("explore", { model: "tiny-dense", mode: "neurons" })).toBe("#/explore?model=tiny-dense&mode=neurons");
    expect(formatDeepLink("playground", { tab: undefined })).toBe("#/playground");
    expect(buildShareableUrl("security", { denied: "1" })).toContain("#/security?denied=1");
  });
});
