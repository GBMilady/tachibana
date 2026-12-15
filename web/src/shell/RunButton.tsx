// The one filled control of the screen: Run, after the menus. Its words are the view's
// (`Run`, `Run all`, `Send`, `Run eval`, `Run op`); while the view runs it reads Stop.
// Unavailable (faint on raised, with a rule) where nothing runs: the Settings tab.

import { runStop } from "../actions/effects";
import { tip } from "../controls/tip";
import { ACTION, VIEW } from "../gen/ids";
import { lab, labSubmodeRunner } from "../store/lab";
import { ui, useStore, viewModules, webTabRunner } from "../store/store";
import { viewDef } from "../store/tables";
import type { Sources } from "./readout";
import { activeWebTabOf } from "./viewRegistry";

export function RunButton({ sources }: { sources: Sources }) {
  const webTab = useStore(ui, activeWebTabOf);
  const wtRunner = useStore(webTabRunner);
  const labMode = useStore(lab, (s) => s.mode);
  const labSub = useStore(labSubmodeRunner, (r) => r[labMode]);
  const module = useStore(viewModules, (m) => m[sources.view]);
  const def = viewDef(sources.describe, sources.view);

  if (webTab) {
    if (!wtRunner) {
      return (
        <button type="button" className="primary" disabled>
          <span className="glyph" aria-hidden="true">▸</span>
          Run
        </button>
      );
    }
    return (
      <button
        type="button"
        className="primary"
        onClick={() => (wtRunner.running ? wtRunner.stop() : wtRunner.run())}
      >
        <span className="glyph" aria-hidden="true">
          {wtRunner.running ? "■" : "▸"}
        </span>
        {wtRunner.running ? wtRunner.stopLabel : wtRunner.label}
      </button>
    );
  }

  const { running, canRun, two } = sources.shell;
  const subLab = sources.view === VIEW.lab && labMode !== "form";
  const able = running ? !!module?.stop : !!module?.run && canRun;
  const label = subLab
    ? running
      ? (labSub?.stopLabel ?? def.stop_label)
      : (labSub?.runLabel ?? "Run")
    : running
      ? def.stop_label
      : two && def.run_label_two
        ? def.run_label_two
        : def.run_label;
  return (
    <button type="button" className="primary" disabled={!able} data-tip={tip.action(ACTION.run)} onClick={runStop}>
      <span className="glyph" aria-hidden="true">
        {running ? "■" : "▸"}
      </span>
      {label}
    </button>
  );
}
