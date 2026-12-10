// The tokens of a pane: each piece as the model wrote it, in the order it was shown. A
// piece is text and stays text, whatever it holds. The colour of a piece is a role: one
// of the three heat steps for its log-probability (the steps begin where the core's
// table says, `describe.tokens.heat`; `app.css` paints them only while heat is on), faint
// for a special token, heavy for the mark a retune leaves.
//
// The stream is the page's hot path, so the pieces are drawn in blocks of 64 that are
// memoised: a new token draws its own block again and no other.

import { memo, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { Tokens as TokenTable } from "../types/common";
import type { PieceOfPrefix } from "../types/events";
import type { RunItem } from "../types/run";

const BLOCK = 64;

/** The class of a log-probability's heat step: none above the first threshold, then
    `h1`, `h2`, `h3`. */
export function heatClass(logprob: number, steps: readonly number[]): string {
  const [first = -0.7, second = -2.3, third = -4.6] = steps;
  if (logprob > first) return "";
  if (logprob > second) return "h1";
  return logprob > third ? "h2" : "h3";
}

/** A piece with its blanks made visible, as the token table shows one: the marks are the
    core's (`describe.tokens`). */
export function pieceMarks(piece: string, marks: Pick<TokenTable, "space" | "newline" | "tab" | "empty">): string {
  if (piece === "") return marks.empty;
  return Array.from(piece, (c) => (c === "\n" ? marks.newline : c === " " ? marks.space : c === "\t" ? marks.tab : c)).join("");
}

interface BlockProps {
  items: RunItem[];
  from: number;
  to: number;
  heat: readonly number[];
}

const Block = memo(function Block({ items, from, to, heat }: BlockProps) {
  const out = [];
  for (let i = from; i < to; i++) {
    const item = items[i];
    if (!item) continue;
    if ("marker" in item) {
      out.push(
        <span key={i} className="marker">
          {` ${item.marker} `}
        </span>,
      );
      continue;
    }
    const cls = item.special ? "special" : heatClass(item.logprob, heat);
    out.push(
      <span key={i} className={cls || undefined} title={`log-p ${item.logprob.toFixed(2)}`}>
        {item.piece}
      </span>,
    );
  }
  return <>{out}</>;
});

export interface TokensProps {
  /** What the pane holds; only ever appended to while a run goes on. */
  items: RunItem[];
  /** How many of them to show. */
  count: number;
  /** Where the heat steps begin (`describe.tokens.heat`). */
  heat: readonly number[];
}

export function Tokens({ items, count, heat }: TokensProps) {
  const blocks = [];
  for (let from = 0; from < count; from += BLOCK) blocks.push(<Block key={from} items={items} from={from} to={Math.min(count, from + BLOCK)} heat={heat} />);
  return <>{blocks}</>;
}

/** The prompt as it was fed, dimmed before the tokens; its special tokens faint. */
export function Prefix({ pieces, fallback }: { pieces: PieceOfPrefix[]; fallback: string }) {
  if (pieces.length === 0) return fallback ? <span className="prefix">{fallback}</span> : null;
  return (
    <span className="prefix">
      {pieces.map((p, i) => (p.special ? (
        <span key={i} className="special">
          {p.text}
        </span>
      ) : (
        p.text
      )))}
    </span>
  );
}

/** The key to the heat steps, in probabilities: the steps are log-probabilities (the
    core's table), so `-0.7` reads `0.5`. The words are the terminal's inspector's. */
export function HeatLegend({ heat, long }: { heat: readonly number[]; long?: boolean }) {
  const [a, b, c] = heat.map((step) => String(Number(Math.exp(step).toPrecision(1))));
  return (
    <span className="legend">
      <span className="h0">{long ? `p above ${a}` : `p ${a}+`}</span>
      <span className="h1">{long ? `${b} to ${a}` : `${b}+`}</span>
      <span className="h2">{long ? `${c} to ${b}` : `${c}+`}</span>
      <span className="h3">{long ? `below ${c}` : "less"}</span>
    </span>
  );
}

// ---- a pane's output -----------------------------------------------------------------------------

/** Scrolls what a pane holds by a key of the table, as the terminal's pane does: Up and
    Down a few lines, PgUp and PgDn nearly a screen, Home to the top, End to the latest.
    True when the key was one of them. */
export function scrollByKey(el: HTMLElement | null, key: string): boolean {
  if (!el) return false;
  const page = Math.max(48, el.clientHeight * 0.9);
  const by: Record<string, number> = { Up: -48, Down: 48, PgUp: -page, PgDn: page, Home: -el.scrollHeight, End: el.scrollHeight };
  const d = by[key];
  if (d === undefined) return false;
  el.scrollTop = Math.max(0, el.scrollTop + d);
  return true;
}

export interface OutputProps {
  /** The prompt as it was fed; before the core said so, the prompt as it was sent. */
  prefix: PieceOfPrefix[];
  prompt: string;
  items: RunItem[];
  count: number;
  heat: readonly number[];
  /** The side is being written: the stream cursor stands after the last piece. */
  streaming: boolean;
  /** What stands there while there is nothing to show. */
  placeholder: ReactNode;
  /** Nothing has run and nothing is starting. */
  empty: boolean;
}

/** What a model wrote after the prompt: the prompt dimmed, the pieces, the cursor while
    it streams. It follows the latest piece unless the reader has scrolled away from it. */
export function Output({ prefix, prompt, items, count, heat, streaming, placeholder, empty }: OutputProps) {
  const box = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  useLayoutEffect(() => {
    const el = box.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [count, streaming, empty]);
  const scrolled = () => {
    const el = box.current;
    if (el) follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
  };
  return (
    <div ref={box} className="scroll" onScroll={scrolled}>
      <div className="output" aria-live="off">
        {empty ? (
          <span className="placeholder">{placeholder}</span>
        ) : (
          <>
            <Prefix pieces={prefix} fallback={prompt} />
            <Tokens items={items} count={count} heat={heat} />
            {streaming ? <span className="cursor" /> : null}
          </>
        )}
      </div>
    </div>
  );
}

/** Whether the window matches a media query (a column that stands elsewhere when the
    window is wide, a pane that does not take the keyboard first when its column is a panel). */
export function useMedia(query: string): boolean {
  const [matches, setMatches] = useState(() => mediaMatches(query));
  useEffect(() => {
    if (typeof matchMedia !== "function") return;
    const list = matchMedia(query);
    const changed = () => setMatches(list.matches);
    changed();
    list.addEventListener("change", changed);
    return () => list.removeEventListener("change", changed);
  }, [query]);
  return matches;
}

/** The same, asked once (a key handler). False where there is no window to measure. */
export function mediaMatches(query: string): boolean {
  return typeof matchMedia === "function" && matchMedia(query).matches;
}
