// A toggle: "name value", the same shape as a stepper without the arrows. A switch when
// its value is on or off; a control that takes the next of a few choices otherwise.

import type { KeyboardEvent, MouseEvent, ReactNode } from "react";

export interface ToggleProps {
  name: ReactNode;
  value: ReactNode;
  label: string;
  valueText?: string;
  /** On or off, for a switch; left out for a control that walks its choices. */
  checked?: boolean;
  tip?: string;
  className?: string;
  onToggle: (dir: 1 | -1) => void;
}

export function Toggle({ name, value, label, valueText, checked, tip, className, onToggle }: ToggleProps) {
  const key = (e: KeyboardEvent) => {
    const more = e.key === "ArrowUp" || e.key === "Enter" || e.key === " " || e.key === "+" || e.key === "=";
    const less = e.key === "ArrowDown" || e.key === "-";
    if (!more && !less) return;
    e.preventDefault();
    e.stopPropagation();
    onToggle(more ? 1 : -1);
  };
  const menu = (e: MouseEvent) => {
    e.preventDefault();
    onToggle(-1);
  };
  return (
    <span className={className ? `ctl ${className}` : "ctl"} tabIndex={0} role={checked === undefined ? "button" : "switch"} aria-checked={checked} aria-label={label} aria-valuetext={checked === undefined ? (valueText ?? (typeof value === "string" ? value : undefined)) : undefined} data-tip={tip} onClick={() => onToggle(1)} onContextMenu={menu} onKeyDown={key}>
      <span className="k">{name}</span>
      <span className="v">{value}</span>
    </span>
  );
}
