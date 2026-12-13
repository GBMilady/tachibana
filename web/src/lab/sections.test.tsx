import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import evalJson from "../fixtures/eval_job.json";
import type { BarsSection, HeatmapSection, LinesSection, ResultView, ScatterSection, Section, TableSection, TextPairSection, TokensSection } from "../types/lab";
import { SectionView, tableOrder } from "./Sections";
import type { SectionUi } from "./Sections";

// One section of each kind. The table is the recorded view of an eval job; the six other
// kinds have no recording yet (the fixtures hold one result view), so each is written here
// in the shape `ops::view` documents and `Section::to_json` writes.
const view = evalJson.view as unknown as ResultView;
const lt = "<";
const hostile = `${lt}img ${"sr"}c=x onerror="document.title=1">`;
const base = { header: [[{ text: "model ", role: "muted" as const }, { text: "tiny-dense", role: "text" as const, bold: true }]], footer: [[{ text: "a note", role: "faint" as const }]] };

const heatmap: HeatmapSection = {
  ...base,
  kind: "heatmap",
  title: "heads",
  rows: ["L0", "L1"],
  cols: ["H0", "H1", hostile],
  cells: [
    [{ v: 0.2, text: "0.20", num: "0.2000" }, { v: 1.0, text: "1.00", num: "1.0000", detail: ["entropy 1.46"] }, { v: null, text: "" }],
    [{ v: 0.6, text: "0.60", num: "0.6000" }, { v: 0.2, text: "0.20", num: "0.2000" }, { v: 0.4, text: hostile, num: "0.4000" }],
  ],
  scale: { min: 0.2, max: 1.0, diverging: false },
  drill: true,
  row_bars: true,
};
const bars: BarsSection = { ...base, kind: "bars", title: "components", items: [{ label: "PC1", value: 0.75, display: "0.7500", tone: "bar" }, { label: hostile, value: -0.25, display: "-0.2500", tone: "warn", lo: -0.3, hi: -0.2 }], min: -0.3, max: 0.75 };
const scatter: ScatterSection = {
  ...base,
  kind: "scatter",
  title: "projection",
  points: [
    { x: 0, y: 0, groups: ["word", "doc 0", "resid_post.0"], label: "The" },
    { x: 2, y: 4, groups: ["space", "doc 0", "resid_post.0"], label: hostile },
    { x: 1, y: 1, groups: ["word", "doc 1", "resid_post.1"], label: "Wired" },
  ],
  by: ["class", "document", "layer"],
  groups: [["word", "space"], ["doc 0", "doc 1"], ["resid_post.0", "resid_post.1"]],
  mode: 0,
  roles: ["bar", "n64", "good"],
  bounds: { x0: -0.1, x1: 2.1, y0: -0.2, y1: 4.2 },
};
const pair: TextPairSection = {
  ...base,
  kind: "text_pair",
  title: "side by side",
  a: { label: "tiny-dense n64", text: "The Wired is", tokens: [{ piece: "The", logprob: -0.1 }, { piece: " Wired", logprob: -3 }, { piece: " is", logprob: -5 }] },
  b: { label: "tiny-moe n64", text: `The ${hostile}`, tokens: [{ piece: "The", logprob: -0.1 }, { piece: ` ${hostile}`, logprob: -1 }] },
  common: 1,
  first_difference: 1,
};
const tokens: TokensSection = { ...base, kind: "tokens", title: "tokens", rows: [{ label: "tiny-dense", tokens: [{ piece: "The", logprob: -0.1 }, { piece: hostile, logprob: -3 }, { piece: "plain" }] }], tokens: [] };
const lines: LinesSection = { kind: "lines", title: "message", header: [], footer: [], lines: ["The job was cancelled.", hostile] };

function ui(part: Partial<SectionUi> = {}): SectionUi {
  return { row: 0, col: 0, heat: [-0.7, -2.3, -4.6], onMove: vi.fn(), onOpen: vi.fn(), onSort: vi.fn(), onMode: vi.fn(), ...part };
}

afterEach(cleanup);

describe("the sections of a result view", () => {
  it("has a component for each of the seven kinds, with the section's header and footer lines in their roles", () => {
    const kinds: Section[] = [heatmap, bars, view.sections[0]!, scatter, pair, tokens, lines];
    expect(kinds.map((s) => s.kind).sort()).toEqual(["bars", "heatmap", "lines", "scatter", "table", "text_pair", "tokens"]);
    for (const section of kinds) {
      const { container, unmount } = render(<SectionView section={section} ui={ui()} />);
      expect(container.querySelector(`.section[data-kind="${section.kind}"]`)).toBeTruthy();
      if (section.header.length) {
        const first = container.querySelector(".section-head .seg") as HTMLElement;
        expect(first.textContent).toBe(section.header[0]![0]!.text);
        // the role is the core's name, as a custom property: no colour is written here
        expect(first.style.getPropertyValue("--c")).toBe(`var(--${section.header[0]![0]!.role})`);
      }
      // markup in a label, a cell, a token or a line stays text
      expect(container.querySelector("img, [onerror]")).toBeNull();
      unmount();
    }
    expect(document.title).not.toMatch(/1/);
  });

  it("draws a table from the recorded view of a job: its columns, what each cell shows, and its order", async () => {
    const section = view.sections.find((s) => s.kind === "table" && s.title === "report.prompts") as TableSection;
    const on = ui({ row: 1 });
    render(<SectionView section={section} ui={on} />);
    expect(screen.getAllByRole("columnheader").map((th) => th.textContent)).toEqual(section.columns.map((c) => c.label));
    const rows = screen.getAllByRole("row").slice(1);
    expect(rows.map((tr) => Array.from(tr.querySelectorAll("td")).map((td) => td.textContent))).toEqual(section.text);
    expect(rows[1]!.getAttribute("aria-selected")).toBe("true");
    const user = userEvent.setup();
    await user.click(rows[2]!);
    expect(on.onMove).toHaveBeenCalledWith(2, 0);
    await user.dblClick(rows[0]!);
    expect(on.onOpen).toHaveBeenCalledWith(0, 0);
    await user.click(screen.getAllByRole("columnheader")[4]!);
    expect(on.onSort).toHaveBeenCalledWith(4);
    // sorted by hand, by the values (not by what the cells show); the section's own order without
    const tokensAt = section.columns.findIndex((c) => c.num);
    const byTokens = [...section.rows.keys()].sort((a, b) => (section.rows[a]![tokensAt] as number) - (section.rows[b]![tokensAt] as number));
    expect(tableOrder(section, { column: tokensAt, descending: false })).toEqual(byTokens);
    expect(tableOrder(section, { column: tokensAt, descending: true })).toEqual([...byTokens].reverse());
    expect(tableOrder(section, undefined)).toEqual([...section.rows.keys()]);
    expect(tableOrder({ ...section, sort: { column: tokensAt, descending: true } }, undefined)).toEqual([...byTokens].reverse());
  });

  it("draws a table's selector line and the lines about the cursor row", async () => {
    const section: TableSection = { ...base, kind: "table", title: "FP32", columns: [{ key: "scale", label: "scale", num: true }, { key: "token", label: "token", num: false }], rows: [[-2, "a"], [2, null]], text: [["-2", "a"], ["2", "-"]], detail: [[[{ text: "at -2", role: "text" }]], [[{ text: "at +2", role: "n64" }]]], select: { label: "scale", items: ["-2", "+2"], group: "quant" } };
    const on = ui({ row: 1 });
    render(<SectionView section={section} ui={on} />);
    expect(screen.getByText("at +2")).toBeTruthy();
    expect(screen.queryByText("at -2")).toBeNull();
    expect(screen.getByRole("button", { name: "+2" }).getAttribute("aria-pressed")).toBe("true");
    await userEvent.setup().click(screen.getByRole("button", { name: "-2" }));
    expect(on.onMove).toHaveBeenCalledWith(0, 0);
  });

  it("draws a heatmap as a grid of cells whose strength is a custom property, with the cursor cell's figure and the row's bars", async () => {
    const on = ui({ row: 0, col: 1 });
    const { container } = render(<SectionView section={heatmap} ui={on} />);
    const grid = screen.getByRole("grid", { name: "heads" });
    expect(grid.style.getPropertyValue("--cols")).toBe("3");
    const cells = within(grid).getAllByRole("gridcell");
    expect(cells.map((c) => c.textContent)).toEqual(["0.20", "1.00", "", "0.60", "0.20", hostile]);
    // 0 at the scale's least value, 1 at its greatest; a cell without a value is not marked
    expect(cells.map((c) => Number(c.style.getPropertyValue("--v")).toFixed(2))).toEqual(["0.00", "1.00", "0.00", "0.50", "0.00", "0.25"]);
    expect(cells[1]!.getAttribute("aria-selected")).toBe("true");
    expect(container.querySelector(".hm-at")?.textContent).toContain("L0 × H1");
    expect(container.querySelector(".hm-at")?.textContent).toContain("1.0000");
    expect(container.querySelector(".hm-at")?.textContent).toContain("entropy 1.46");
    expect(container.querySelector(".hm-at")?.textContent).toContain("Enter opens this cell");
    // the cursor row's values as bars, largest first
    expect(Array.from(container.querySelectorAll(".bars .meter .val")).map((v) => v.textContent)).toEqual(["1.0000", "0.2000"]);
    const user = userEvent.setup();
    await user.click(cells[3]!);
    expect(on.onMove).toHaveBeenCalledWith(1, 0);
    await user.dblClick(cells[4]!);
    expect(on.onOpen).toHaveBeenCalledWith(1, 1);
    // a diverging map marks by distance from zero, and what is below zero by its own role
    cleanup();
    render(<SectionView section={{ ...heatmap, row_bars: false, scale: { min: -1, max: 0.5, diverging: true }, cells: [[{ v: -1, text: "-1" }, { v: 0.5, text: "0.5" }, { v: 0, text: "0" }]], rows: ["L0"] }} ui={ui()} />);
    const signed = screen.getAllByRole("gridcell");
    expect(signed.map((c) => Number(c.style.getPropertyValue("--v")))).toEqual([1, 0.5, 0]);
    expect(signed.map((c) => c.hasAttribute("data-below"))).toEqual([true, false, false]);
  });

  it("draws bars as meters on the section's scale, each in the role the core names", () => {
    const { container } = render(<SectionView section={bars} ui={ui({ row: 1 })} />);
    const meters = Array.from(container.querySelectorAll(".view-bars .meter"));
    expect(meters.map((m) => m.getAttribute("aria-valuenow"))).toEqual(["1", String(0.25 / 0.75)]);
    expect(meters.map((m) => m.querySelector(".val")?.textContent)).toEqual(["0.7500", "-0.2500   -0.3000 to -0.2000"]);
    const rows = Array.from(container.querySelectorAll<HTMLElement>(".bar-row"));
    expect(rows.map((r) => r.style.getPropertyValue("--c"))).toEqual(["var(--bar)", "var(--warn)"]);
    expect(rows[1]!.getAttribute("aria-selected")).toBe("true");
    cleanup();
    // sorted by hand: by size
    const sorted = render(<SectionView section={bars} ui={ui({ sort: { column: 0, descending: false } })} />);
    expect(Array.from(sorted.container.querySelectorAll(".view-bars .meter .val")).map((v) => v.textContent?.slice(0, 7))).toEqual(["-0.2500", "0.7500"]);
  });

  it("draws a scatter as points of an SVG, coloured by the group of the chosen colouring", async () => {
    const on = ui({ row: 2 });
    const { container } = render(<SectionView section={scatter} ui={on} />);
    const points = Array.from(container.querySelectorAll<SVGLineElement>("svg.scatter line"));
    expect(points.length).toBe(3);
    // inside the frame the core gives: x grows to the right, y upward
    expect(points.map((p) => [Number(p.getAttribute("x1")).toFixed(1), Number(p.getAttribute("y1")).toFixed(1)])).toEqual([["4.5", "95.5"], ["95.5", "4.5"], ["50.0", "72.7"]]);
    expect(points.map((p) => p.style.getPropertyValue("--c"))).toEqual(["var(--bar)", "var(--n64)", "var(--bar)"]);
    expect(points[2]!.hasAttribute("data-at")).toBe(true);
    expect(points[1]!.querySelector("title")?.textContent).toBe(`${hostile}   space`);
    expect(Array.from(container.querySelectorAll(".legend-groups .seg")).map((s) => s.textContent)).toEqual(["● word", "● space"]);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "layer" }));
    expect(on.onMode).toHaveBeenCalledWith(2);
    cleanup();
    const byLayer = render(<SectionView section={scatter} ui={ui({ mode: 2 })} />);
    expect(Array.from(byLayer.container.querySelectorAll<SVGLineElement>("svg.scatter line")).map((p) => p.style.getPropertyValue("--c"))).toEqual(["var(--bar)", "var(--bar)", "var(--n64)"]);
    expect(screen.getByRole("button", { name: "layer" }).getAttribute("aria-pressed")).toBe("true");
    cleanup();
    render(<SectionView section={{ ...scatter, points: [], bounds: null }} ui={ui()} />);
    expect(screen.getByText("The projection has no points.")).toBeTruthy();
  });

  it("draws two texts side by side with what differs marked, and token rows with their heat steps", () => {
    const { container } = render(<SectionView section={pair} ui={ui()} />);
    const sides = Array.from(container.querySelectorAll(".text-pair .view-text"));
    expect(sides.map((s) => s.textContent)).toEqual(["The Wired is", `The ${hostile}`]);
    // heat by the thresholds describe gives; from the first difference on, heavy
    expect(Array.from(sides[0]!.querySelectorAll("span")).map((s) => s.className)).toEqual(["", "h2 differs", "h3 differs"]);
    expect(container.textContent).toContain("the same for 1 tokens; what differs from token 2 on is heavy");
    cleanup();
    const strip = render(<SectionView section={tokens} ui={ui()} />);
    expect(Array.from(strip.container.querySelectorAll(".view-text span")).map((s) => s.className)).toEqual(["", "h2", ""]);
    expect(strip.container.querySelector(".view-text")?.textContent).toBe(`The${hostile}plain`);
    cleanup();
    const plain = render(<SectionView section={lines} ui={ui()} />);
    expect(Array.from(plain.container.querySelectorAll(".view-lines p")).map((p) => p.textContent)).toEqual(["The job was cancelled.", hostile]);
  });
});
