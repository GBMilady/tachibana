// The token palette: the special tokens of the tokenizer and the mood tags, as the core
// lists them (`describe`, `tokens`). The one chosen goes into the message at the caret. A
// special token typed into a message is tokenized as the token, not as text.

import { useState } from "react";
import type { KeyboardEvent } from "react";
import { closeFloats, openDialog } from "../actions/effects";
import { PANE } from "../gen/ids";
import { status } from "../store/store";
import { tables } from "../store/tables";

/** Every token the palette offers, in the core's order: the specials, then a tag per mood. */
export function paletteTokens(): string[] {
  const t = tables.get()?.tokens;
  if (!t) return [];
  return [...t.specials.map((s) => s.text), ...t.moods.map((m) => `<mood:${m}>`)];
}

function Palette({ onPick }: { onPick: (token: string) => void }) {
  const [query, setQuery] = useState("");
  const [at, setAt] = useState(0);
  const q = query.trim().toLowerCase();
  const shown = paletteTokens().filter((t) => t.toLowerCase().includes(q));
  const active = Math.min(at, Math.max(0, shown.length - 1));
  const key = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      const token = shown[active];
      if (token !== undefined) onPick(token);
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "ArrowRight" || e.key === "ArrowLeft") {
      if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && query) return;
      e.preventDefault();
      e.stopPropagation();
      const by = e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : -1;
      setAt((active + by + shown.length) % Math.max(1, shown.length));
    }
  };
  return (
    <div data-pane={PANE.palette}>
      <label className="ask">
        <span className="muted">find</span>
        <input
          className="field"
          type="text"
          spellCheck={false}
          placeholder="type to narrow: Enter inserts the highlighted one"
          aria-label="Find a token"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setAt(0);
          }}
          onKeyDown={key}
        />
      </label>
      <div className="palette" role="listbox" aria-label="Tokens">
        {shown.map((t, i) => (
          <button key={t} type="button" className="btn mono" role="option" aria-selected={i === active} tabIndex={-1} onClick={() => onPick(t)}>
            {t}
          </button>
        ))}
        {shown.length === 0 ? <span className="muted">No token has that in it.</span> : null}
      </div>
    </div>
  );
}

/** Opens the palette; `insert` puts the chosen token into the message. */
export function openTokenPalette(insert: (token: string) => void): void {
  const t = tables.get()?.tokens;
  if (!t) return;
  openDialog({
    title: "Token palette",
    meta: `${t.specials.length} special tokens, ${t.moods.length} mood tags`,
    text: "A reply starts with its mood tag. A special token typed into a message is tokenized as the token, not as text.",
    body: (
      <Palette
        onPick={(token) => {
          closeFloats();
          insert(token);
          status(`${token} is in the message`);
        }}
      />
    ),
    cancel: "Close",
  });
}
