// A text button: no fill, no bracket, no key cap (its key is in its balloon). It acts
// without taking the keyboard from the pane it is in, unless `takesFocus` (a control of
// the strip is a tab stop of its own).

import type { MouseEvent, ReactNode } from "react";

export interface TextButtonProps {
  onPress: () => void;
  tip?: string;
  label?: string;
  className?: string;
  disabled?: boolean;
  /** One of a pair or a row of buttons: the current one is heavy. */
  pressed?: boolean;
  /** Done: `+ flagged good` in the good role. */
  on?: boolean;
  takesFocus?: boolean;
  children?: ReactNode;
}

export function TextButton({ onPress, tip, label, className, disabled, pressed, on, takesFocus, children }: TextButtonProps) {
  const cls = ["btn", on ? "is-on" : "", className ?? ""].filter(Boolean).join(" ");
  const down = (e: MouseEvent) => {
    if (!takesFocus) e.preventDefault();
  };
  const click = (e: MouseEvent<HTMLButtonElement>) => {
    e.stopPropagation();
    if (!takesFocus) {
      const pane = e.currentTarget.closest<HTMLElement>("[data-pane]");
      if (pane && !pane.contains(document.activeElement)) pane.focus();
    }
    onPress();
  };
  return (
    <button type="button" className={cls} tabIndex={takesFocus ? 0 : -1} disabled={disabled} data-tip={tip} aria-label={label} aria-pressed={pressed} onMouseDown={down} onClick={click}>
      {children}
    </button>
  );
}
