// The one way a component sets geometry that depends on data: custom properties, through
// the style object (which the server's policy allows; a style attribute in markup it does
// not). `app.css` reads them: `--v` is a bar's length from 0 to 1, `--x` and `--y` are
// where a float stands. Nothing but a custom property can be set through here, and the
// Rust side (`tests/web_page.rs`) refuses a `style` prop that is not `vars(..)`.

import type { CSSProperties } from "react";

export type Vars = Partial<Record<`--${string}`, string | number | null | undefined>>;

export function vars(values: Vars): CSSProperties {
  const out: Record<string, string> = {};
  for (const [name, value] of Object.entries(values)) {
    if (value === null || value === undefined || !name.startsWith("--")) continue;
    out[name] = String(value);
  }
  return out as CSSProperties;
}

/** A length in pixels. */
export function px(n: number): string {
  return `${Math.round(n)}px`;
}
