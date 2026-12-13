// A list with a cursor row. The row is filled with `sel` while its pane has the keyboard
// and with `raised` when it does not (`app.css`); the caret column holds the caret.

import { useEffect, useRef } from "react";
import type { MouseEvent, ReactNode } from "react";

export function List({ label, className, children }: { label: string; className?: string; children?: ReactNode }) {
  return (
    <div className={className ? `list ${className}` : "list scroll"} role="listbox" aria-label={label}>
      {children}
    </div>
  );
}

export interface ItemProps {
  selected?: boolean;
  disabled?: boolean;
  /** One step in from the caret column (an entry under a group name). */
  indent?: boolean;
  tip?: string;
  className?: string;
  onSelect?: () => void;
  /** A double click: the row's own action (run the model). */
  onOpen?: () => void;
  /** A right click: the row's actions. */
  onMenu?: () => void;
  children?: ReactNode;
}

export function Item({ selected, disabled, indent, tip, className, onSelect, onOpen, onMenu, children }: ItemProps) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // the cursor row stays in sight when the keyboard moves it
    if (selected) ref.current?.scrollIntoView?.({ block: "nearest" });
  }, [selected]);
  const menu = (e: MouseEvent) => {
    if (!onMenu) return;
    e.preventDefault();
    onMenu();
  };
  const cls = ["item", indent ? "indent" : "", className ?? ""].filter(Boolean).join(" ");
  return (
    <div ref={ref} className={cls} role="option" aria-selected={selected === true} aria-disabled={disabled ? true : undefined} data-tip={tip} onClick={onSelect} onDoubleClick={onOpen} onContextMenu={menu}>
      {children}
    </div>
  );
}

export function GroupName({ children }: { children?: ReactNode }) {
  return <div className="group-name">{children}</div>;
}
