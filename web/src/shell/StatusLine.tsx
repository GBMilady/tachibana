// The status line: the one place a message goes (`! ..` a warning, `× ..` something that
// did not happen), and at its right the keys of the pane that has the keyboard, from the
// action table's hints.

import { perform } from "../actions/effects";
import { platform, shownKeys } from "../actions/keys";
import { link } from "../bus/client";
import { LOCAL, PANE } from "../gen/ids";
import type { PaneId } from "../gen/ids";
import { ui, useStore } from "../store/store";
import { hintsFor, viewDef } from "../store/tables";
import type { Action } from "../types/common";
import type { Sources } from "./readout";

const MARK = { "": "", warn: "! ", error: "× " } as const;

function acts(action: Action): boolean {
  return !(action.effect.kind === "local" && (action.effect.name === LOCAL.none || action.effect.name === LOCAL.key));
}

const EXPLORE_HINTS: [string, string][] = [
  ["R", "trace"],
  ["Space", "play"],
  ["C", "3rd-person"],
  ["1-6", "3D mode"],
  ["←/→", "token"],
  ["↑/↓", "depth"],
  ["G", "ghost"],
  ["O", "orbit"],
  ["0", "reset cam"],
];

export function StatusLine({ sources }: { sources: Sources }) {
  const message = useStore(ui, (u) => u.message);
  const kind = useStore(ui, (u) => u.messageKind);
  const focused = useStore(ui, (u) => u.pane);
  const webTab = useStore(ui, (u) => u.webTab ?? (u.exploreOpen ? "explore" : null));
  const menu = useStore(ui, (u) => u.menu !== null);
  const keys = useStore(ui, (u) => u.dialog !== null && "builtin" in u.dialog && u.dialog.builtin === "keys");
  const online = useStore(link);
  const def = viewDef(sources.describe, sources.view);
  const pane: PaneId | undefined = menu ? PANE.menubar : keys ? PANE.keyref : (focused ?? def.panes[0]?.id);
  const hints = pane ? hintsFor(sources.describe, sources.view, pane) : [];
  const on = platform();
  const shown = online.online ? { text: message, kind } : { text: online.reason, kind: "error" as const };
  return (
    <footer className="status">
      <span className="message" role="status" aria-live="polite" data-kind={shown.kind}>
        {shown.text ? MARK[shown.kind] + shown.text : ""}
      </span>
      <span className="hints">
        {webTab === "explore"
          ? EXPLORE_HINTS.map(([k, label]) => (
              <span key={k} className="hint">
                <kbd>{k}</kbd>
                {label}
              </span>
            ))
          : hints.map((a, i) => (
              <span key={`${a.shown} ${a.hint}`} className={i > 1 && i < hints.length - 2 ? "hint low" : "hint"} onClick={acts(a) ? () => void perform(a, 1) : undefined}>
                <kbd>{shownKeys(a, on) || a.shown}</kbd>
                {a.hint}
              </span>
            ))}
      </span>
    </footer>
  );
}
