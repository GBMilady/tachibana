// The title at the top of a column: name, what it holds, and at the right its actions.

import type { ReactNode } from "react";

export function Title({ name, meta, actions, className }: { name: ReactNode; meta?: ReactNode; actions?: ReactNode; className?: string }) {
  return (
    <div className={className ? `title ${className}` : "title"}>
      <span className="name">{name}</span>
      {meta !== undefined && meta !== "" ? <span className="meta">{meta}</span> : null}
      {actions ? <span className="actions">{actions}</span> : null}
    </div>
  );
}
