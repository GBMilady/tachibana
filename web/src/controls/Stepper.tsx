// A stepper: "name value", with its two arrows on hover or focus. A click or the wheel up
// is more, a right click or the wheel down is less; with the keyboard, Up and Down (and
// + and -). What a step is belongs to whoever owns the value (`onStep`).

import type { KeyboardEvent, MouseEvent, ReactNode, WheelEvent } from "react";

export interface StepperProps {
  /** The short name on the control. */
  name: ReactNode;
  value: ReactNode;
  /** A word after the value (`fixed`), dropped where space is short. */
  unit?: ReactNode;
  /** The full name, for assistive technology and the balloon's title. */
  label: string;
  /** The value as text, for assistive technology. */
  valueText?: string;
  tip?: string;
  className?: string;
  /** The value is at its lower / upper end: the arrow is faint and does nothing. */
  atMin?: boolean;
  atMax?: boolean;
  onStep: (dir: 1 | -1) => void;
}

export function Stepper({ name, value, unit, label, valueText, tip, className, atMin, atMax, onStep }: StepperProps) {
  const key = (e: KeyboardEvent) => {
    const more = e.key === "ArrowUp" || e.key === "+" || e.key === "=" || e.key === "Enter" || e.key === " ";
    const less = e.key === "ArrowDown" || e.key === "-";
    if (!more && !less) return;
    e.preventDefault();
    e.stopPropagation();
    onStep(more ? 1 : -1);
  };
  const click = (e: MouseEvent) => {
    if (!(e.target as HTMLElement).closest(".step")) onStep(1);
  };
  const menu = (e: MouseEvent) => {
    e.preventDefault();
    onStep(-1);
  };
  const wheel = (e: WheelEvent) => onStep(e.deltaY < 0 ? 1 : -1);
  return (
    <span className={className ? `ctl ${className}` : "ctl"} tabIndex={0} role="spinbutton" aria-label={label} aria-valuetext={valueText ?? (typeof value === "string" ? value : undefined)} data-tip={tip} onClick={click} onContextMenu={menu} onWheel={wheel} onKeyDown={key}>
      <button type="button" className="step" tabIndex={-1} aria-label="less" disabled={atMin} onClick={() => onStep(-1)}>
        ◂
      </button>
      <span className="k">{name}</span>
      <span className="v">{value}</span>
      {unit ? <span className="unit long">{unit}</span> : null}
      <button type="button" className="step" tabIndex={-1} aria-label="more" disabled={atMax} onClick={() => onStep(1)}>
        ▸
      </button>
    </span>
  );
}
