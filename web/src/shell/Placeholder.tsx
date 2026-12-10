// What stands in the body for a view whose package has not landed: one named, empty pane.
// The shell around it (menus, strip, keys, balloons) is whole; the view itself is the
// package's that owns the file in `views/`.

import { useEffect } from "react";
import { Pane } from "../controls/Pane";
import { Title } from "../controls/Title";
import type { PaneId, ViewId } from "../gen/ids";
import { registerView, setViewShell } from "../store/store";

export function usePlaceholder(view: ViewId, inspect: boolean): void {
  useEffect(() => {
    setViewShell(view, { inspect });
    // nothing runs from a view that is not built: no `run`, so the button is unavailable
    return registerView(view, {});
  }, [view, inspect]);
}

export function EmptyPane({ id, name, first, children }: { id: PaneId; name: string; first?: boolean; children?: string }) {
  return (
    <Pane id={id} first={first} grow label={name}>
      <Title name={name} />
      <p className="empty">{children ?? "This view is not built yet."}</p>
    </Pane>
  );
}
