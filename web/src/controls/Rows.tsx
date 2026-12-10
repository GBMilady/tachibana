// Definition rows: a label and its value. Used by Detail, State, the inspector, summaries,
// About. `mono` sets a value that is an id or a path in the measuring face.

import type { ReactNode } from "react";

export function Rows({ className, children }: { className?: string; children?: ReactNode }) {
  return <dl className={className ? `rows ${className}` : "rows"}>{children}</dl>;
}

export function Row({ label, mono, className, children }: { label: ReactNode; mono?: boolean; className?: string; children?: ReactNode }) {
  const cls = [mono ? "mono" : "", className ?? ""].filter(Boolean).join(" ") || undefined;
  return (
    <>
      <dt>{label}</dt>
      <dd className={cls}>{children}</dd>
    </>
  );
}

/** A line across both columns: a heading, a sentence. */
export function WideRow({ className, children }: { className?: string; children?: ReactNode }) {
  return <dt className={className ? `wide ${className}` : "wide"}>{children}</dt>;
}
