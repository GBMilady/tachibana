import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { fixtures } from "../bus/fake";
import type { RunItem } from "../types/run";
import { HeatLegend, heatClass, Output, pieceMarks, Prefix, scrollByKey, Tokens } from "./Tokens";

const heat = fixtures.describe.tokens.heat;
const token = (piece: string, logprob = -0.1, special = false): RunItem => ({ id: 1, piece, special, logprob, entropy: 1, rank: 0 });

afterEach(cleanup);

describe("tokens", () => {
  it("colours a piece by the step its log-probability falls in, from the core's thresholds", () => {
    expect(heat).toEqual([-0.7, -2.3, -4.6]);
    expect([-0.1, -0.7, -1, -2.3, -3, -4.6, -9].map((lp) => heatClass(lp, heat))).toEqual(["", "h1", "h1", "h2", "h2", "h3", "h3"]);
    const { container } = render(<Tokens items={[token("a", -0.1), token("b", -1), token("c", -3), token("d", -9), token("<|end|>", -9, true)]} count={5} heat={heat} />);
    expect(Array.from(container.querySelectorAll("span")).map((s) => s.className)).toEqual(["", "h1", "h2", "h3", "special"]);
    expect(container.querySelector("span")?.getAttribute("title")).toBe("log-p -0.10");
  });

  it("keeps markup in a piece as text", () => {
    // (written in parts: the page's own source never holds a tag that carries an address)
    const hostile = ["<im", "g s", "rc=x onerror=alert(1)>"].join("") + ["<scr", "ipt>alert(2)</scr", "ipt>"].join("");
    const { container } = render(
      <div>
        <Prefix pieces={[{ text: hostile, special: false }]} fallback="" />
        <Tokens items={[token(hostile), { marker: hostile }]} count={2} heat={heat} />
      </div>,
    );
    expect(container.querySelectorAll("img, script").length).toBe(0);
    expect(container.textContent).toBe(`${hostile}${hostile} ${hostile} `);
  });

  it("shows only what is counted, with the mark of a retune between the tokens", () => {
    const items = [token("one"), token(" two"), { marker: "[FP32]" }, token(" three")];
    const { container, rerender } = render(<Tokens items={items} count={2} heat={heat} />);
    expect(container.textContent).toBe("one two");
    rerender(<Tokens items={items} count={4} heat={heat} />);
    expect(container.textContent).toBe("one two [FP32]  three");
    expect(container.querySelector(".marker")?.textContent).toBe(" [FP32] ");
  });

  it("draws a new token without drawing the blocks before it again", () => {
    const items: RunItem[] = Array.from({ length: 130 }, (_, i) => token(`t${i} `));
    const { container, rerender } = render(<Tokens items={items} count={130} heat={heat} />);
    const first = container.querySelector("span");
    const inSecond = container.querySelectorAll("span")[64];
    const inThird = container.querySelectorAll("span")[129];
    items.push(token("new"));
    rerender(<Tokens items={items} count={131} heat={heat} />);
    // the nodes of what was drawn are the same nodes; only the last block grew
    expect(container.querySelector("span")).toBe(first);
    expect(container.querySelectorAll("span")[64]).toBe(inSecond);
    expect(container.querySelectorAll("span")[129]).toBe(inThird);
    expect(container.querySelectorAll("span").length).toBe(131);
    expect(container.textContent?.endsWith("t129 new")).toBe(true);
  });

  it("marks the blanks of a piece as the core's table says", () => {
    const marks = fixtures.describe.tokens;
    expect(pieceMarks(" computers", marks)).toBe("·computers");
    expect(pieceMarks("\n", marks)).toBe("¶");
    expect(pieceMarks("\ta b", marks)).toBe("→a·b");
    expect(pieceMarks("", marks)).toBe("∅");
  });

  it("names the heat steps in probabilities", () => {
    const { container } = render(<HeatLegend heat={heat} long />);
    expect(Array.from(container.querySelectorAll(".legend span")).map((s) => s.textContent)).toEqual(["p above 0.5", "0.1 to 0.5", "0.01 to 0.1", "below 0.01"]);
  });
});

describe("a pane's output", () => {
  it("says what would run while there is nothing, and shows the cursor while it streams", () => {
    const props = { prefix: [], prompt: "The Wired is", items: [token(" here")], heat, placeholder: "Pick a model and press Run." };
    const { container, rerender } = render(<Output {...props} count={0} streaming={false} empty />);
    expect(container.textContent).toBe("Pick a model and press Run.");
    rerender(<Output {...props} count={1} streaming empty={false} />);
    // the prompt as it was sent stands in for the prompt as it was fed until the core says
    expect(container.querySelector(".prefix")?.textContent).toBe("The Wired is");
    expect(container.querySelector(".output")?.textContent).toBe("The Wired is here");
    expect(container.querySelector(".cursor")).not.toBeNull();
    expect(container.querySelector(".output")?.getAttribute("aria-live")).toBe("off");
    rerender(<Output {...props} prefix={[{ text: "<|bos|>", special: true }, { text: "The Wired is", special: false }]} count={1} streaming={false} empty={false} />);
    expect(container.querySelector(".cursor")).toBeNull();
    expect(container.querySelector(".prefix .special")?.textContent).toBe("<|bos|>");
  });

  it("scrolls by the keys of the table", () => {
    const el = document.createElement("div");
    Object.defineProperties(el, { clientHeight: { value: 200 }, scrollHeight: { value: 1000 } });
    el.scrollTop = 500;
    expect(scrollByKey(el, "Up")).toBe(true);
    expect(el.scrollTop).toBe(452);
    scrollByKey(el, "PgDn");
    expect(el.scrollTop).toBe(632);
    scrollByKey(el, "Home");
    expect(el.scrollTop).toBe(0);
    expect(scrollByKey(el, "x")).toBe(false);
    expect(scrollByKey(null, "Up")).toBe(false);
  });
});
