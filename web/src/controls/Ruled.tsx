// A rule with a title on it: heads a section that stands below another. `sub` is a rule
// inside a pane (it heads a part, so it takes neither the caret nor the focus colour);
// `Fold` is a rule that folds its part, with the fold mark in the caret column.

import type { ReactNode } from "react";

export function Ruled({ name, meta, tail, sub, className }: { name: ReactNode; meta?: ReactNode; tail?: ReactNode; sub?: boolean; className?: string }) {
  const cls = ["ruled", sub ? "sub" : "", className ?? ""].filter(Boolean).join(" ");
  return (
    <div className={cls}>
      <span className="name">{name}</span>
      {meta !== undefined && meta !== "" ? <span className="meta">{meta}</span> : null}
      {tail ? <span className="tail">{tail}</span> : null}
    </div>
  );
}

export function Fold({ name, meta, open, onToggle }: { name: ReactNode; meta?: ReactNode; open: boolean; onToggle: () => void }) {
  return (
    <button type="button" className="ruled fold" tabIndex={-1} aria-expanded={open} onMouseDown={(e) => e.preventDefault()} onClick={onToggle}>
      <span className="name">{name}</span>
      {meta !== undefined && meta !== "" ? <span className="meta">{meta}</span> : null}
    </button>
  );
}
