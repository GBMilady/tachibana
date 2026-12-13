// Studio Bar Cluster Target Switcher Pill: shows the active cluster node target
// (`local`, `auto`, or any registered peer) and lets operators switch execution routing
// from anywhere via Radix DropdownMenu (`modal={false}` for strict CSP).

import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { useQuery } from "@tanstack/react-query";
import { Check, Network } from "lucide-react";
import { openWebTab } from "../../actions/effects";
import { authState, setTargetNode } from "../../bus/auth";
import { call } from "../../bus/client";
import { QKEY } from "../../bus/query";
import { OP } from "../../gen/ids";
import { status, useStore } from "../../store/store";

interface PeerSummary {
  id: string;
  name: string;
  is_local: boolean;
  status: string;
  latency_ms?: number | null;
}

export function ClusterPill() {
  const auth = useStore(authState);
  const current = auth.targetNode;

  const nodesQ = useQuery({
    queryKey: QKEY.clusterNodes,
    queryFn: async () => {
      try {
        const res = (await call(OP.cluster_nodes, { refresh: false }, { node: "local" })) as { nodes?: PeerSummary[] };
        return res.nodes ?? [];
      } catch {
        return [] as PeerSummary[];
      }
    },
    staleTime: 30_000,
    retry: false,
  });

  const peers = (nodesQ.data ?? []).filter((n) => !n.is_local);
  const label = current === "" ? "local" : current;

  const pick = (target: string, note: string) => {
    setTargetNode(target);
    status(note);
  };

  return (
    <DropdownMenu.Root modal={false}>
      <DropdownMenu.Trigger asChild>
        <button
          type="button"
          className={`studio-cluster-pill${current ? " remote" : ""}`}
          aria-label={`Cluster execution target: ${label}`}
          title="Switch cluster execution target node"
        >
          <Network size={12} aria-hidden="true" />
          <span className="mono cut">{label}</span>
        </button>
      </DropdownMenu.Trigger>

      <DropdownMenu.Portal>
        <DropdownMenu.Content className="rx-menu" sideOffset={6} align="start">
          <DropdownMenu.Label className="rx-menu-label">Execution Target</DropdownMenu.Label>
          <DropdownMenu.Item
            className={`rx-menu-item${current === "" ? " active" : ""}`}
            onSelect={() => pick("", "Routed to local daemon.")}
          >
            <span className="rx-menu-name">local (this node)</span>
            <span className="rx-menu-check" aria-hidden="true">{current === "" ? <Check size={12} /> : null}</span>
          </DropdownMenu.Item>
          <DropdownMenu.Item
            className={`rx-menu-item${current === "auto" ? " active" : ""}`}
            onSelect={() => pick("auto", "Routed to auto (node with most free RAM).")}
          >
            <span className="rx-menu-name">auto (most free RAM)</span>
            <span className="rx-menu-check" aria-hidden="true">{current === "auto" ? <Check size={12} /> : null}</span>
          </DropdownMenu.Item>

          {peers.length > 0 ? (
            <>
              <DropdownMenu.Separator className="rx-menu-sep" />
              <DropdownMenu.Label className="rx-menu-label">Cluster Peers ({peers.length})</DropdownMenu.Label>
              {peers.map((p) => (
                <DropdownMenu.Item
                  key={p.id}
                  className={`rx-menu-item${current === p.name ? " active" : ""}`}
                  onSelect={() => pick(p.name, `Routed to peer ${p.name}.`)}
                >
                  <span className="rx-menu-name">
                    {p.name}
                    {p.latency_ms !== null && p.latency_ms !== undefined ? ` (${p.latency_ms}ms)` : ""}
                  </span>
                  <span className="rx-menu-check" aria-hidden="true">
                    {current === p.name ? <Check size={12} /> : null}
                  </span>
                </DropdownMenu.Item>
              ))}
            </>
          ) : null}

          <DropdownMenu.Separator className="rx-menu-sep" />
          <DropdownMenu.Item className="rx-menu-item" onSelect={() => openWebTab("cluster")}>
            <span className="rx-menu-name">Manage Cluster Mesh →</span>
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}
