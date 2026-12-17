import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import describeJson from "../../fixtures/describe.json";
import { OP } from "../../gen/ids";
import { tables } from "../../store/tables";
import type { Describe } from "../../types/common";
import { CodeDiffView } from "./CodeDiffView";
import { CodeEditor, FallbackCodeEditor } from "./CodeEditor";
import CodeMirrorEditor, { lintJsonSource, lintTachibanaSource } from "./CodeMirrorEditor";

afterEach(cleanup);

describe("CodeMirrorEditor Markdown, live lint diagnostics, and CodeDiffView", () => {
  it("renders CodeMirrorEditor with language='markdown' cleanly", () => {
    const onChange = vi.fn();
    render(
      <CodeMirrorEditor
        value={"# Experiment Notes\n\n- Compare **N64-QAT** vs `FP32`\n"}
        onChange={onChange}
        language="markdown"
        ariaLabel="Markdown cell"
      />,
    );

    const root = document.querySelector('[data-editor="codemirror"]');
    expect(root?.getAttribute("data-lang")).toBe("markdown");
    expect(document.querySelector(".cm-content")?.textContent).toContain("Experiment Notes");
  });

  it("mounts CodeEditor with language='markdown' and preserves lightweight FallbackCodeEditor props", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    const onRun = vi.fn();

    render(
      <FallbackCodeEditor
        value={"# Title\nBody"}
        onChange={onChange}
        language="markdown"
        ariaLabel="Fallback markdown"
        onRunShortcut={onRun}
      />,
    );

    const box = screen.getByRole("textbox", { name: "Fallback markdown" });
    box.focus();
    await user.keyboard("{Shift>}{Enter}{/Shift}");
    expect(onRun).toHaveBeenCalledTimes(1);

    cleanup();

    render(
      <CodeEditor
        value={"## Summary\nDone"}
        onChange={onChange}
        language="markdown"
        ariaLabel="Lazy markdown editor"
      />,
    );

    await waitFor(() => {
      const root = document.querySelector('[data-editor="codemirror"]');
      expect(root?.getAttribute("data-lang")).toBe("markdown");
    });
  });

  it("detects JSON syntax errors with accurate diagnostic ranges and accepts valid JSON", () => {
    expect(lintJsonSource('{"model": "tiny-dense", "steps": 12}')).toEqual([]);
    expect(lintJsonSource("   ")).toEqual([]);

    const broken = '{\n  "model": "tiny-dense",\n  "steps": }\n';
    const diags = lintJsonSource(broken);
    expect(diags.length).toBe(1);
    expect(diags[0]?.severity).toBe("error");
    expect(diags[0]?.source).toBe("json");
    expect(diags[0]!.from).toBeGreaterThanOrEqual(0);
    expect(diags[0]!.to).toBeGreaterThan(diags[0]!.from);
    expect(diags[0]!.to).toBeLessThanOrEqual(broken.length);
    expect(diags[0]!.message.length).toBeGreaterThan(0);

    // Mount in CodeMirrorEditor with invalid JSON to ensure linter + lintGutter run cleanly
    render(<CodeMirrorEditor value={broken} onChange={vi.fn()} language="json" ariaLabel="Broken JSON" />);
    expect(document.querySelector('[data-lang="json"]')).toBeTruthy();
    expect(document.querySelector(".cm-gutter-lint")).toBeTruthy();
  });

  it("detects unbalanced delimiters, unclosed strings, and unknown @ops in TachibanaScript", () => {
    const describeFixture = describeJson as unknown as Describe;
    tables.set(describeFixture);

    const valid = `# valid script\nlet r = @${OP.tokenize}(text: "hello")\nemit(r)\n`;
    expect(lintTachibanaSource(valid)).toEqual([]);

    const bad = [
      `let a = @${OP.tokenize}(text: "unterminated`,
      "let b = (1 + [2, 3)",
      "let c = @nonexistent_lab_op(x: 1)",
    ].join("\n");

    const diags = lintTachibanaSource(bad);
    expect(diags.some((d) => d.severity === "error" && /unclosed.*string/i.test(d.message))).toBe(true);
    expect(diags.some((d) => d.severity === "error" && /mismatched|unclosed/i.test(d.message))).toBe(true);
    expect(diags.some((d) => d.severity === "warning" && d.message.includes("@nonexistent_lab_op"))).toBe(true);
  });

  it("renders CodeDiffView in both side-by-side and unified modes without errors in jsdom", async () => {
    const docA = JSON.stringify({ model: "tiny-dense", quant: "fp32", kl: 0.12 }, null, 2);
    const docB = JSON.stringify({ model: "tiny-dense", quant: "n64", kl: 0.34, extra: true }, null, 2);

    const { rerender } = render(
      <CodeDiffView
        original={docA}
        modified={docB}
        mode="side-by-side"
        originalLabel="A: fp32"
        modifiedLabel="B: n64"
        language="json"
        ariaLabel="Artifact diff"
      />,
    );

    await waitFor(() => {
      const el = document.querySelector('[data-diff="codemirror"]');
      expect(el?.getAttribute("data-diff-state")).toBe("ready");
      expect(el?.getAttribute("data-diff-mode")).toBe("side-by-side");
    });

    expect(document.querySelector(".cm-mergeView")).toBeTruthy();
    expect(document.querySelectorAll(".cm-mergeViewEditor").length).toBe(2);
    expect(document.querySelector(".codediff-head")?.textContent).toContain("A: fp32");
    expect(document.querySelector(".codediff-head")?.textContent).toContain("B: n64");

    rerender(
      <CodeDiffView
        original={docA}
        modified={docB}
        mode="unified"
        originalLabel="A: fp32"
        modifiedLabel="B: n64"
        language="json"
        ariaLabel="Artifact diff"
      />,
    );

    await waitFor(() => {
      const el = document.querySelector('[data-diff="codemirror"]');
      expect(el?.getAttribute("data-diff-state")).toBe("ready");
      expect(el?.getAttribute("data-diff-mode")).toBe("unified");
    });

    expect(document.querySelector(".codediff-unified .cm-editor")).toBeTruthy();
    expect(document.querySelector(".codediff-unified .cm-content")?.textContent).toContain('"n64"');
  });
});
