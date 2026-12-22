// The tabs: the digit is the key, the second line reports the view (a running view has
// the busy dot before it), the heavy rule marks the one in front. Includes web-only consoles
// (`7 3D`, `8 Cluster`, `9 Harness`, `0 Security`), active cluster route pill, auth badge,
// and the memory guard's readout.

import { openWebTab, perform, setView } from "../actions/effects";
import { authState, signOut } from "../bus/auth";
import { ScrollCue } from "../components/ui/ScrollCue";
import { tip } from "../controls/tip";
import { ACTION } from "../gen/ids";
import { memoryReadout } from "../store/resources";
import { ui, useStore, viewShells } from "../store/store";
import type { WebTab } from "../store/store";
import { actionOf } from "../store/tables";
import type { Sources } from "./readout";
import { activeWebTabOf, listWebViews, useWorkbenchViews } from "./viewRegistry";

export function Tabs({ sources }: { sources: Sources }) {
  const shells = useStore(viewShells);
  const webTab = useStore(ui, activeWebTabOf);
  useWorkbenchViews();
  const auth = useStore(authState);
  const { describe, view } = sources;
  const guard = actionOf(describe, ACTION.tools_memory_guard, view);
  const memory = memoryReadout(sources.resources);
  const webViews = listWebViews();
  // (a console's second line is a live fact or nothing: where calls go when it is not here)
  const webInfo = (id: string, fallback: string) => {
    if (id === "cluster") return auth.targetNode;
    if (id === "explore" || id === "artifacts" || id === "harness" || id === "security") return "";
    return fallback;
  };
  return (
    <nav className="tabs" role="tablist" aria-label="Views">
      <ScrollCue trackClassName="tabs-scroll" surface="surface" follow={webTab ?? view}>
        {describe.views.map((v) => (
          <button key={v.id} type="button" className="tab" role="tab" tabIndex={!webTab && v.id === view ? 0 : -1} aria-selected={!webTab && v.id === view} data-tip={tip.view(v.id)} onClick={() => setView(v.id)}>
            <span className="digit">{v.key}</span>
            <span className="name">{v.name}</span>
            <span className="info" data-busy={String(shells[v.id].running)}>
              {shells[v.id].info}
            </span>
          </button>
        ))}
        {webViews.map((wv) => (
          <button
            key={wv.id}
            type="button"
            className="tab web-only"
            aria-pressed={webTab === wv.id}
            data-tip={tip.text(wv.tipTitle, wv.tipBody)}
            onClick={() => openWebTab(wv.id as WebTab)}
          >
            {wv.key ? <span className="digit">{wv.key}</span> : null}
            <span className="name">{wv.id === "explore" ? wv.title : wv.shortName}</span>
            {webInfo(wv.id, wv.defaultInfo) ? <span className="info">{webInfo(wv.id, wv.defaultInfo)}</span> : null}
          </button>
        ))}
      </ScrollCue>
      <div className="tabs-tail">
        {auth.mode === "auth" && auth.principal && (
          <div className="tab-pill-group">
            <span className="nav-pill accent">
              {auth.principal.name}
              {auth.principal.role && auth.principal.role !== auth.principal.name ? (
                <span className="nav-pill-role"> · {auth.principal.role}</span>
              ) : null}
            </span>
            <button type="button" className="nav-pill danger" onClick={() => void signOut()}>Sign out</button>
          </div>
        )}
        <button type="button" className="memory" data-tip={tip.action(ACTION.tools_memory_guard)} onClick={() => guard && void perform(guard, 1)}>
          <span className="label">Memory guard</span>
          <span className="info">
            <span className="policy">{memory.policy}</span>
            {memory.figures}
          </span>
        </button>
      </div>
    </nav>
  );
}
