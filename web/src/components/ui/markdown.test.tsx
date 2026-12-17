import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ChatMirror } from "../../store/chat";
import { TranscriptPane, hasRichMarkdown } from "../../views/chat/TranscriptPane";
import { RichMarkdown } from "./RichMarkdown";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function makeMirror(turn: {
  user: string;
  raw: string;
  visible: string;
  mood?: string;
  open?: boolean;
}): ChatMirror {
  return {
    sessionId: "s-md",
    phase: "ready",
    running: Boolean(turn.open),
    sending: "",
    reply: turn.open
      ? {
          turn: 0,
          raw: turn.raw,
          visible: turn.visible,
          mood: turn.mood ?? "",
          tokens: 4,
          macTps: 12,
          prime: null,
          whole: true,
        }
      : null,
    error: "",
    state: {
      schema: "lain-eval/chat_state/v1",
      session_id: "s-md",
      model: "tiny-dense",
      turns: 1,
      transcript: [
        {
          user: turn.user,
          raw: turn.raw,
          visible: turn.visible,
          mood: turn.mood ?? "",
          stop: turn.open ? null : "end",
          open: Boolean(turn.open),
          stats: { generated: 8 },
        },
      ],
      panel: {
        mood: turn.mood ?? "",
        mood_index: 0,
        moods_total: 1,
        tier_score: 0,
        ctx: null,
        memory: [],
        episodes: [],
        heuristics: [],
        tools: [],
        specials: [],
        window: [0],
        flags: [],
        last_turn: null,
      },
      config: {},
    } as unknown as ChatMirror["state"],
  };
}

describe("RichMarkdown — AST Markdown + KaTeX math", () => {
  it("renders GFM headings, bold/italic emphasis, inline code, lists, and blockquotes", () => {
    const md = [
      "# Heading One",
      "## Heading Two",
      "### Heading Three",
      "",
      "Paragraph with **strong text**, *italic text*, and `inline_code()`.",
      "",
      "- Alpha item",
      "- Beta item",
      "",
      "> Quoted note",
    ].join("\n");

    const { container } = render(<RichMarkdown text={md} />);

    expect(container.querySelector("h1")?.textContent).toBe("Heading One");
    expect(container.querySelector("h2")?.textContent).toBe("Heading Two");
    expect(container.querySelector("h3")?.textContent).toBe("Heading Three");
    expect(container.querySelector("strong")?.textContent).toBe("strong text");
    expect(container.querySelector("em")?.textContent).toBe("italic text");
    expect(container.querySelector("code")?.textContent).toBe("inline_code()");
    expect(container.querySelectorAll("li")).toHaveLength(2);
    expect(container.querySelector("blockquote")?.textContent).toContain("Quoted note");
  });

  it("wraps GFM tables in .md-table-wrap with .md-table", () => {
    const md = [
      "| Model | Quant | CE |",
      "| --- | --- | --- |",
      "| tiny-dense | fp32 | 2.14 |",
      "| tiny-moe | n64-qat | 2.31 |",
    ].join("\n");

    const { container } = render(<RichMarkdown text={md} />);

    const wrap = container.querySelector(".md-table-wrap");
    expect(wrap).not.toBeNull();
    const table = wrap?.querySelector("table.md-table");
    expect(table).not.toBeNull();
    expect(table?.querySelectorAll("thead th")).toHaveLength(3);
    expect(table?.querySelectorAll("tbody tr")).toHaveLength(2);
    expect(table?.textContent).toContain("tiny-moe");
  });

  it("renders fenced code blocks with language badge and 1-click Copy button", async () => {
    const md = [
      "```python",
      "def kl(p, q):",
      "    return p * (p / q)",
      "```",
    ].join("\n");

    const user = userEvent.setup();
    const writeText = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue(undefined);
    const { container } = render(<RichMarkdown text={md} />);

    expect(container.querySelector(".md-code-lang")?.textContent).toBe("python");
    const copyBtn = screen.getByRole("button", { name: "Copy code" });
    await user.click(copyBtn);

    expect(writeText).toHaveBeenCalledWith("def kl(p, q):\n    return p * (p / q)");
    expect(copyBtn.textContent).toBe("Copied");
  });

  it("renders inline and display KaTeX math into .katex nodes", () => {
    const md = [
      "Inline energy: $E = mc^2$.",
      "",
      "$$",
      "\\text{KL}(p \\| q)",
      "$$",
    ].join("\n");

    const { container } = render(<RichMarkdown text={md} />);

    const katexNodes = container.querySelectorAll(".katex");
    expect(katexNodes.length).toBeGreaterThanOrEqual(2);
    expect(container.querySelector(".katex-display")).not.toBeNull();
    expect(container.textContent).toContain("mc");
    expect(container.textContent).toContain("KL");
  });

  it("renders links and images as safe non-navigating spans and escapes raw HTML", () => {
    const hostile = ["<scr", "ipt>alert(1)</scr", "ipt>"].join("");
    const md = `See [Tachibana Docs](https://example.com/docs) and ![Diagram](https://example.com/fig.png) ${hostile}`;

    const { container } = render(<RichMarkdown text={md} />);

    expect(container.querySelectorAll("a")).toHaveLength(0);
    expect(container.querySelectorAll("img")).toHaveLength(0);
    expect(container.querySelectorAll("script")).toHaveLength(0);

    const linkSpan = container.querySelector(".md-link");
    expect(linkSpan?.textContent).toBe("Tachibana Docs");
    expect(linkSpan?.getAttribute("title")).toBe("https://example.com/docs");

    const imgBadge = container.querySelector(".md-img-badge");
    expect(imgBadge?.textContent).toBe("[Diagram]");
    expect(container.textContent).toContain("alert(1)");
  });

  it("survives malformed LaTeX without throwing", () => {
    const broken = [
      "Broken inline: $\\frac{1}{$",
      "",
      "$$",
      "\\notarealcommand{",
      "$$",
    ].join("\n");

    const { container } = render(<RichMarkdown text={broken} />);
    expect(container.querySelector(".rich-md")).not.toBeNull();
    expect(container.textContent).toContain("Broken inline:");
  });
});

describe("TranscriptPane — plain-text parity vs rich Markdown rendering", () => {
  it("distinguishes plain prose from rich Markdown and KaTeX in hasRichMarkdown", () => {
    expect(hasRichMarkdown("Hello from model.")).toBe(false);
    expect(hasRichMarkdown("Costs $5 and $10 today.")).toBe(false);
    expect(hasRichMarkdown("Here is **bold** text.")).toBe(true);
    expect(hasRichMarkdown("Energy $E = mc^2$")).toBe(true);
    expect(hasRichMarkdown("$$\n\\text{KL}(p \\| q)\n$$")).toBe(true);
    expect(hasRichMarkdown("```rust\nfn main() {}\n```")).toBe(true);
    expect(hasRichMarkdown("| a | b |\n|---|---|\n| 1 | 2 |")).toBe(true);
  });

  it("preserves exact synchronous .said.textContent parity for plain replies", () => {
    const mirror = makeMirror({
      user: "hello",
      raw: "<mood:smile>Hello from model.",
      visible: "Hello from model.",
      mood: "smile",
    });

    const { container } = render(
      <TranscriptPane m={mirror} raw={false} onFlagTurn={() => undefined} onRecordPair={() => undefined} />,
    );

    const said = container.querySelectorAll(".turn .said");
    expect(said[0]?.textContent).toBe("hello");
    expect(said[1]?.textContent).toBe("Hello from model.");
    expect(container.querySelector(".turn .rich-md")).toBeNull();
  });

  it("renders rich Markdown and KaTeX inside .said for completed formatted replies, and stays plain in raw/streaming modes", async () => {
    const formatted = "Here is **KL divergence** $E = mc^2$:\n\n```ts\nconst x = 1;\n```";
    const mirror = makeMirror({
      user: "explain",
      raw: `<mood:calm>${formatted}`,
      visible: formatted,
      mood: "calm",
    });

    const { container, rerender } = render(
      <TranscriptPane m={mirror} raw={false} onFlagTurn={() => undefined} onRecordPair={() => undefined} />,
    );

    await waitFor(() => {
      expect(container.querySelector(".turn .said .rich-md")).not.toBeNull();
      expect(container.querySelector(".turn .said .katex")).not.toBeNull();
      expect(container.querySelector(".turn .said .md-code-lang")?.textContent).toBe("ts");
    });

    // In raw mode, render literal raw text without RichMarkdown
    rerender(
      <TranscriptPane m={mirror} raw={true} onFlagTurn={() => undefined} onRecordPair={() => undefined} />,
    );
    expect(container.querySelector(".turn .said .rich-md")).toBeNull();
    expect(container.querySelectorAll(".turn .said")[1]?.textContent).toBe(`<mood:calm>${formatted}`);

    // While streaming, keep plain text + cursor without RichMarkdown
    const streamingMirror = makeMirror({
      user: "explain",
      raw: `<mood:calm>${formatted}`,
      visible: formatted,
      mood: "calm",
      open: true,
    });
    rerender(
      <TranscriptPane m={streamingMirror} raw={false} onFlagTurn={() => undefined} onRecordPair={() => undefined} />,
    );
    expect(container.querySelector(".turn .said .rich-md")).toBeNull();
    expect(container.querySelector(".turn .said .cursor")).not.toBeNull();
  });
});
