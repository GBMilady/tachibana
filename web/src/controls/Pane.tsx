// A pane: a focusable region of a view. The panes are the page's tab stops, in the
// terminal's Tab order; the one that has the keyboard shows the caret in its title and
// fills its cursor row (`app.css`). `id` is a pane id of the view's list in `describe`.

import type { KeyboardEvent, ReactNode } from "react";
import type { PaneId } from "../gen/ids";

export interface PaneProps {
  id: PaneId;
  /** The pane the keyboard starts in when the view opens. */
  first?: boolean;
  /** Takes the height that is left in its column. */
  grow?: boolean;
  className?: string;
  /** What the balloon says of it: `text:<title>|<text>`, or another tip. */
  tip?: string;
  label?: string;
  onKeyDown?: (e: KeyboardEvent<HTMLElement>) => void;
  children?: ReactNode;
}

export function Pane({ id, first, grow, className, tip, label, onKeyDown, children }: PaneProps) {
  const cls = ["pane", grow ? "grow" : "", className ?? ""].filter(Boolean).join(" ");
  return (
    <section className={cls} tabIndex={0} data-pane={id} data-first={first ? "" : undefined} data-tip={tip} aria-label={label} onKeyDown={onKeyDown}>
      {children}
    </section>
  );
}
