// A bar: a filled length on a rule, its label before it and its number after it, as the
// terminal draws one. The length is the custom property `--v` (0 to 1).

import type { ReactNode } from "react";
import { vars } from "./vars";

export interface MeterProps {
  label?: ReactNode;
  /** The filled part, 0 to 1. */
  fraction: number;
  /** The number after the bar. */
  value?: ReactNode;
  /** `n64`: the bar is the console's colour. */
  tone?: "n64";
  /** What the bar says, for assistive technology (`71 of 512 tokens`). */
  text?: string;
}

export function Meter({ label, fraction, value, tone, text }: MeterProps) {
  const v = Number.isFinite(fraction) ? Math.min(1, Math.max(0, fraction)) : 0;
  return (
    <div className="meter" data-tone={tone} role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={v} aria-valuetext={text}>
      <span>{label}</span>
      <span className="track" style={vars({ "--v": v })} />
      <span className="val">{value}</span>
    </div>
  );
}
