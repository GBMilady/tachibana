// 8 Cluster: Multi-node lab & homelab mesh topology, resource aggregation, peer
// registration, UI call routing selector, and parallel multi-node broadcast sweeps.

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { authState, setTargetNode } from "../bus/auth";
import { call } from "../bus/client";
import { errorText } from "../bus/errors";
import { QKEY } from "../bus/query";
import type { ClusterReply } from "../components/ui/ClusterPill";
import { CodeEditor } from "../components/ui/CodeEditor";
import { UiRadixSelect, UiSwitch } from "../components/ui/primitives";
import type { UiSelectOption } from "../components/ui/primitives";
import { OP } from "../gen/ids";
import { status, useStore } from "../store/store";

const BROADCAST_OP_OPTIONS: readonly UiSelectOption[] = [
  { value: OP.models, label: "Models (list)" },
  { value: OP.models_loaded, label: "Loaded models" },
  { value: OP.resources, label: "Resources (RAM & CPU)" },
  { value: OP.jobs, label: "Active & queued jobs" },
  { value: OP.adapters, label: "Cart-LoRA adapters" },
  { value: OP.prompts, label: "Prompt library" },
  { value: OP.settings_get, label: "Effective settings" },
  { value: OP.artifacts_list, label: "Captured artifacts" },
  { value: OP.eval, label: "Eval suite" },
  { value: OP.bench, label: "Benchmark" },
  { value: OP.score, label: "Score prompt" },
  { value: OP.generate, label: "Generate completion" },
];

function fmtGiB(bytes?: number | null): string {
  if (!bytes) return "—";
  return `${(bytes / (1024 ** 3)).toFixed(1)} GiB`;
}

export function ClusterView() {
  const qc = useQueryClient();
  const auth = useStore(authState);

  // Add peer form
  const [peerName, setPeerName] = useState("");
  const [peerUrl, setPeerUrl] = useState("https://");
  const [peerToken, setPeerToken] = useState("");
  const [peerTags, setPeerTags] = useState("homelab");
  const [insecureTls, setInsecureTls] = useState(false);

  // Broadcast form
  const [bcastOp, setBcastOp] = useState<string>(OP.models);
  const [bcastArgs, setBcastArgs] = useState("{}");
  const [bcastOut, setBcastOut] = useState<unknown>(null);

  const clusterQ = useQuery({
    queryKey: QKEY.clusterNodes,
    queryFn: async () => (await call(OP.cluster_nodes, { refresh: true }, { node: "local" })) as unknown as ClusterReply,
  });

  const data = clusterQ.data ?? null;
  const busy = clusterQ.isFetching;

  const refresh = async () => {
    try {
      await qc.invalidateQueries({ queryKey: QKEY.clusterNodes });
    } catch (e) {
      status(`Cluster probe failed: ${errorText(e)}`, "error");
    }
  };

  const addPeerMut = useMutation({
    mutationFn: async () => {
      const tags = peerTags.split(",").map((s) => s.trim()).filter(Boolean);
      await call(
        OP.cluster_node_add,
        { name: peerName.trim(), url: peerUrl.trim(), token: peerToken.trim() || undefined, tags, insecure_tls: insecureTls, probe: true },
        { node: "local" },
      );
    },
    onSuccess: () => {
      setPeerName("");
      setPeerToken("");
      void qc.invalidateQueries({ queryKey: QKEY.clusterNodes });
      status("Registered cluster peer.");
    },
    onError: (e) => status(`Add peer failed: ${errorText(e)}`, "error"),
  });

  const removePeerMut = useMutation({
    mutationFn: async (name: string) => {
      await call(OP.cluster_node_remove, { node: name }, { node: "local" });
      return name;
    },
    onSuccess: (name) => {
      if (auth.targetNode === name) setTargetNode("");
      void qc.invalidateQueries({ queryKey: QKEY.clusterNodes });
      status(`Removed peer ${name}`);
    },
    onError: (e) => status(`Remove peer failed: ${errorText(e)}`, "error"),
  });

  async function addPeer(): Promise<void> {
    addPeerMut.mutate();
  }

  async function removePeer(name: string): Promise<void> {
    removePeerMut.mutate(name);
  }

  async function runBroadcast(): Promise<void> {
    try {
      const parsed = JSON.parse(bcastArgs) as Record<string, unknown>;
      const res = await call(OP.cluster_broadcast, { op: bcastOp, arguments: parsed }, { node: "local" });
      setBcastOut(res);
      status(`Cluster broadcast of ${bcastOp} finished`);
    } catch (e) {
      status(`Broadcast failed: ${errorText(e)}`, "error");
    }
  }

  return (
    <div className="plat-view">
      <div className="plat-head">
        <div>
          <div className="plat-title">Cluster</div>
          <div className="plat-sub">
            Connect Tachibana daemons into one cluster. Target any node for Playground, Lab or Observatory calls.
          </div>
        </div>
        <div className="plat-actions">
          <button
            type="button"
            className={`plat-btn${auth.targetNode === "" ? " primary" : ""}`}
            onClick={() => { setTargetNode(""); status("routed to local daemon"); }}
          >
            Route: Local
          </button>
          <button
            type="button"
            className={`plat-btn${auth.targetNode === "auto" ? " primary" : ""}`}
            onClick={() => { setTargetNode("auto"); status("routed to auto (the node with the most free RAM)"); }}
          >
            Route: Auto
          </button>
          <button type="button" className="plat-btn" disabled={busy} onClick={() => void refresh()}>
            {busy ? "Probing…" : "Probe All Peers"}
          </button>
        </div>
      </div>

      {data && (
        <div className="plat-kpis">
          <div className="plat-kpi">
            <div className="plat-kpi-label">Nodes Online</div>
            <div className="plat-kpi-val">{data.online} / {data.count}</div>
          </div>
          <div className="plat-kpi">
            <div className="plat-kpi-label">Cluster Free RAM</div>
            <div className="plat-kpi-val">{fmtGiB(data.aggregate.available_bytes)}</div>
          </div>
          <div className="plat-kpi">
            <div className="plat-kpi-label">Cluster Total RAM</div>
            <div className="plat-kpi-val">{fmtGiB(data.aggregate.total_bytes)}</div>
          </div>
          <div className="plat-kpi">
            <div className="plat-kpi-label">Aggregated Cores</div>
            <div className="plat-kpi-val">{data.aggregate.cores}</div>
          </div>
        </div>
      )}

      <div className="plat-grid">
        {(data?.nodes ?? []).map((n) => {
          const targeted = (n.is_local && auth.targetNode === "") || auth.targetNode === n.name;
          return (
            <div key={n.id} className={`plat-card${targeted ? " active" : ""}`}>
              <div className="plat-card-head">
                <strong>{n.name} {n.is_local ? "(local)" : ""}</strong>
                <span className={`plat-badge ${n.status}`}>{n.status}{n.latency_ms != null ? ` · ${n.latency_ms}ms` : ""}</span>
              </div>
              <div className="plat-sub">{n.url} · v{n.version ?? "?"}</div>
              <div className="plat-sub">
                RAM: {fmtGiB(n.available_bytes)} free / {fmtGiB(n.total_bytes)} · {n.cores ?? "?"} cores
              </div>
              <div className="plat-sub">
                Models ({n.models.length}): {n.models.slice(0, 5).join(", ") || "none"}
                {n.loaded_models.length > 0 ? ` · Loaded: ${n.loaded_models.join(", ")}` : ""}
              </div>
              {n.error && <div className="login-error">{n.error}</div>}
              <div className="plat-actions">
                <button
                  type="button"
                  className={`plat-btn${targeted ? " primary" : ""}`}
                  onClick={() => {
                    setTargetNode(n.is_local ? "" : n.name);
                    status(`Routed UI calls to ${n.name}`);
                  }}
                >
                  {targeted ? "Active Target" : "Target This Node"}
                </button>
                {!n.is_local && (
                  <button type="button" className="plat-btn danger" onClick={() => void removePeer(n.name)}>Remove</button>
                )}
              </div>
            </div>
          );
        })}
      </div>

      <div className="plat-two">
        <div className="plat-card">
          <div className="plat-title">Register Remote Peer Node</div>
          <div className="plat-form-row">
            <label className="login-field">
              <span>Peer Name</span>
              <input className="plat-input" placeholder="homelab-gpu2" value={peerName} onChange={(e) => setPeerName(e.target.value)} />
            </label>
            <label className="login-field">
              <span>Daemon URL</span>
              <input className="plat-input" placeholder="https://10.0.0.42:7164" value={peerUrl} onChange={(e) => setPeerUrl(e.target.value)} />
            </label>
            <label className="login-field">
              <span>Scoped API Token (`tch_...`)</span>
              <input className="plat-input" type="password" value={peerToken} onChange={(e) => setPeerToken(e.target.value)} />
            </label>
            <label className="login-field">
              <span>Tags (csv)</span>
              <input className="plat-input" value={peerTags} onChange={(e) => setPeerTags(e.target.value)} />
            </label>
            <UiSwitch
              checked={insecureTls}
              onCheckedChange={setInsecureTls}
              label="Self-signed TLS"
              className="plat-check"
            />
            <button type="button" className="plat-btn primary" onClick={() => void addPeer()}>Add Peer</button>
          </div>
        </div>

        <div className="plat-card">
          <div className="plat-title">Cluster-Wide Parallel Broadcast</div>
          <div className="plat-form-row">
            <div className="login-field">
              <label htmlFor="cluster-bcast-op">Operation</label>
              <UiRadixSelect
                id="cluster-bcast-op"
                ariaLabel="Operation"
                value={bcastOp}
                onValueChange={setBcastOp}
                options={BROADCAST_OP_OPTIONS}
              />
            </div>
            <button type="button" className="plat-btn primary" onClick={() => void runBroadcast()}>Broadcast to Online Nodes</button>
          </div>
          <CodeEditor language="json" ariaLabel="Broadcast arguments JSON" minRows={4} value={bcastArgs} onChange={(next) => setBcastArgs(next)} />
          {bcastOut !== null && <pre className="plat-pre">{JSON.stringify(bcastOut, null, 2)}</pre>}
        </div>
      </div>
    </div>
  );
}
