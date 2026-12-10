// The one filled control of the screen: Run, after the menus. Its words are the view's
// (`Run`, `Run all`, `Send`, `Run eval`, `Run op`); while the view runs it reads Stop.
// Unavailable (faint on raised, with a rule) where nothing runs: the Settings tab.

import { runStop } from "../actions/effects";
import { tip } from "../controls/tip";
import { ACTION } from "../gen/ids";
import { useStore, viewModules } from "../store/store";
import { viewDef } from "../store/tables";
import type { Sources } from "./readout";

export function RunButton({ sources }: { sources: Sources }) {
  const module = useStore(viewModules, (m) => m[sources.view]);
  const def = viewDef(sources.describe, sources.view);
  const { running, canRun, two } = sources.shell;
  const able = running ? !!module?.stop : !!module?.run && canRun;
  return (
    <button type="button" className="primary" disabled={!able} data-tip={tip.action(ACTION.run)} onClick={runStop}>
      <span className="glyph" aria-hidden="true">
        {running ? "■" : "▸"}
      </span>
      {running ? def.stop_label : two && def.run_label_two ? def.run_label_two : def.run_label}
    </button>
  );
}
