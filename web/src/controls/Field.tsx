// A text field: transparent at rest, raised while it is edited. Enter commits (in a field
// of several rows, Enter without Shift), Esc leaves it and gives the keyboard back to its
// pane. Model text, ids and paths are set in the measuring face; `ui` sets prose.

import { useRef } from "react";
import type { KeyboardEvent } from "react";

export interface FieldProps {
  value: string;
  onChange: (value: string) => void;
  /** Enter. */
  onCommit?: (value: string) => void;
  /** Esc. */
  onCancel?: () => void;
  label: string;
  placeholder?: string;
  /** More than one: a field of that many rows. */
  rows?: number;
  ui?: boolean;
  disabled?: boolean;
  className?: string;
  tip?: string;
  autoFocus?: boolean;
}

export function Field({ value, onChange, onCommit, onCancel, label, placeholder, rows, ui, disabled, className, tip, autoFocus }: FieldProps) {
  const ref = useRef<HTMLInputElement & HTMLTextAreaElement>(null);
  const cls = ["field", ui ? "ui" : "", className ?? ""].filter(Boolean).join(" ");
  const key = (e: KeyboardEvent) => {
    if (e.key === "Enter" && !(rows && rows > 1 && e.shiftKey) && onCommit) {
      e.preventDefault();
      e.stopPropagation();
      onCommit(value);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onCancel?.();
      // the keyboard goes back to the pane the field is in
      const pane = ref.current?.closest<HTMLElement>("[data-pane]");
      if (pane && pane !== ref.current) pane.focus();
      else ref.current?.blur();
    }
  };
  const shared = { ref, className: cls, value, placeholder, disabled, spellCheck: false, autoFocus, "aria-label": label, "data-tip": tip, onKeyDown: key };
  if (rows && rows > 1) return <textarea {...shared} rows={rows} onChange={(e) => onChange(e.target.value)} />;
  return <input {...shared} type="text" onChange={(e) => onChange(e.target.value)} />;
}
