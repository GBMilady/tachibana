// The tabs: the digit is the key, the second line reports the view (a running view has
// the busy dot before it), the heavy rule marks the one in front. Includes web-only consoles
// (`7 3D`, `8 Cluster`, `9 Harness`, `0 Security`), active cluster route pill, auth badge,
// and the memory guard's readout.

import { openExplore, openWebTab, perform, setView } from "../actions/effects";
import { authState, signOut } from "../bus/auth";
import { tip } from "../controls/tip";
import { ACTION } from "../gen/ids";
import { memoryReadout } from "../store/resources";
import { ui, useStore, viewShells } from "../store/store";
import { actionOf } from "../store/tables";
import type { Sources } from "./readout";

export function Tabs({ sources }: { sources: Sources }) {
  const shells = useStore(viewShells);
  const webTab = useStore(ui, (u) => u.webTab ?? (u.exploreOpen ? "explore" : null));
  const auth = useStore(authState);
  const { describe, view } = sources;
  const guard = actionOf(describe, ACTION.tools_memory_guard, view);
  const memory = memoryReadout(sources.resources);
  return (
    <nav className="tabs" role="tablist" aria-label="Views">
      {describe.views.map((v) => (
        <button key={v.id} type="button" className="tab" role="tab" tabIndex={!webTab && v.id === view ? 0 : -1} aria-selected={!webTab && v.id === view} data-tip={tip.view(v.id)} onClick={() => setView(v.id)}>
          <span className="digit">{v.key}</span>
          <span className="name">{v.name}</span>
          <span className="info" data-busy={String(shells[v.id].running)}>
            {shells[v.id].info}
          </span>
        </button>
      ))}
      <button
        type="button"
        className="tab web-only"
        aria-pressed={webTab === "explore"}
        data-tip={tip.text("3D Observatory", "Web-only Three.js explorer: Holo Lattice, 3rd-person chase camera, neuron surgery, 12-slot bank & A/B compare (key 7).")}
        onClick={openExplore}
      >
        <span className="digit">7</span>
        <span className="name">3D</span>
        <span className="info">observatory</span>
      </button>
      <button
        type="button"
        className="tab web-only"
        aria-pressed={webTab === "cluster"}
        data-tip={tip.text("Cluster Mesh", "Multi-node lab & homelab cluster topology, target routing, and parallel broadcast sweeps (key 8).")}
        onClick={() => openWebTab("cluster")}
      >
        <span className="digit">8</span>
        <span className="name">Cluster</span>
        <span className="info">{auth.targetNode || "local"}</span>
      </button>
      <button
        type="button"
        className="tab web-only"
        aria-pressed={webTab === "harness"}
        data-tip={tip.text("Agent Harness", "Autonomous research playbooks, approval gates, structured artifacts, and remote MCP configs (key 9).")}
        onClick={() => openWebTab("harness")}
      >
        <span className="digit">9</span>
        <span className="name">Harness</span>
        <span className="info">agents</span>
      </button>
      <button
        type="button"
        className="tab web-only"
        aria-pressed={webTab === "security"}
        data-tip={tip.text("Security & RBAC", "Users, scoped Bearer API keys, budgets, and live audit log (key 0).")}
        onClick={() => openWebTab("security")}
      >
        <span className="digit">0</span>
        <span className="name">Security</span>
        <span className="info">{auth.principal?.role ?? "local"}</span>
      </button>
      {auth.mode === "auth" && auth.principal && (
        <div className="tab-pill-group">
          <span className="nav-pill accent">{auth.principal.name} · {auth.principal.role}</span>
          <button type="button" className="nav-pill danger" onClick={() => void signOut()}>Sign out</button>
        </div>
      )}
      <button type="button" className="memory" data-tip={tip.action(ACTION.tools_memory_guard)} onClick={() => guard && void perform(guard, 1)}>
        Memory guard
        <span className="info">
          <span className="policy">{memory.policy}</span>
          {memory.figures}
        </span>
      </button>
    </nav>
  );
}
