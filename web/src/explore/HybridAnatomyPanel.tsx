// Hybrid Architecture Anatomy Inspector Panel:
// Summarizes GDN/SSM, SparseAttn/QSA, DenseAttn, Per-Layer Embedding (PLE), multi-stream
// Hyper-Connections (HC), and Shared+Routed MoE layers with an interactive layer-band ribbon
// and stream filter (`All | C0..C3`). Strict CSP: zero inline styles, zero raw HTML injection.

import { useMemo, useState } from "react";
import { Ruled } from "../controls/Ruled";
import { TextButton } from "../controls/TextButton";
import { Title } from "../controls/Title";
import { buildDemoHybrid40L } from "./scenes/hybrid";
import type { HybridArchitectureMap, HybridLayerAnatomy, HybridMixerKind } from "./scenes/hybrid";

export { buildDemoHybrid40L };
export type { HybridArchitectureMap, HybridLayerAnatomy, HybridMixerKind };

export interface HybridAnatomyPanelProps {
  /** Hybrid architecture descriptor (defaults to the 40-layer GDN+QSA+PLE+HC4+MoE reference map). */
  anatomy?: HybridArchitectureMap;
  /** Whether the displayed anatomy is the built-in 40L synthetic reference demo. */
  isDemo?: boolean;
  /** Whether a real model anatomy lookup (`OP.hybrid_anatomy`) is currently in progress. */
  loading?: boolean;
  /** Controlled selected layer index. */
  selectedLayer?: number;
  /** Callback invoked when the user clicks a layer in the band ribbon. */
  onSelectLayer?: (layer: number) => void;
  /** Controlled Hyper-Connection stream filter (`null` = All, `0..hc-1` = single stream). */
  activeStream?: number | null;
  /** Callback invoked when the user selects `All` or `C0..C3`. */
  onSelectStream?: (stream: number | null) => void;
  /** Optional callback when clicking a valid hybrid probe site chip. */
  onSelectSite?: (site: string) => void;
}

function mixerTag(mixer: HybridMixerKind): string {
  switch (mixer.kind) {
    case "recurrent_ssm":
      return "GDN";
    case "sparse_attn":
      return "QSA";
    case "dense_attn":
      return "ATTN";
    case "hybrid":
      return "HYB";
  }
}

function mixerSummary(mixer: HybridMixerKind): string {
  switch (mixer.kind) {
    case "recurrent_ssm":
      return `GDN/SSM (state=${mixer.state_size}, conv=${mixer.conv_kernel})`;
    case "sparse_attn":
      return `SparseAttn/QSA (top_k_blocks=${mixer.top_k_blocks})`;
    case "dense_attn":
      return "DenseAttn";
    case "hybrid":
      return "Hybrid";
  }
}

/** Enumerate canonical Tachibana hybrid probe sites valid on `layer`, respecting `streamFilter`. */
export function validHybridSitesForLayer(layer: HybridLayerAnatomy, streamFilter: number | null): string[] {
  const sites: string[] = [];
  const streams = Math.max(1, layer.hc_streams);
  for (let s = 0; s < streams; s++) {
    if (streamFilter === null || streamFilter === s) {
      sites.push(`hc_stream.${layer.layer}.${s}`);
    }
  }
  if (layer.mixer.kind === "recurrent_ssm" || layer.mixer.kind === "hybrid") {
    sites.push(`ssm_state.${layer.layer}.0`);
    sites.push(`ssm_gate.${layer.layer}`);
  }
  if (layer.mixer.kind === "sparse_attn" || layer.mixer.kind === "hybrid") {
    sites.push(`qsa_indexer.${layer.layer}`);
  }
  if (layer.has_ple) {
    sites.push(`ple.${layer.layer}`);
  }
  if (layer.has_shared_expert) {
    sites.push(`shared_ffn.${layer.layer}`);
  }
  if (layer.moe_routed_experts > 0) {
    sites.push(`routed_expert.${layer.layer}.0`);
  }
  return sites;
}

export function HybridAnatomyPanel({
  anatomy,
  isDemo,
  loading = false,
  selectedLayer,
  onSelectLayer,
  activeStream,
  onSelectStream,
  onSelectSite,
}: HybridAnatomyPanelProps) {
  const showDemoBadge = isDemo ?? anatomy === undefined;
  const map = useMemo(() => anatomy ?? buildDemoHybrid40L(), [anatomy]);
  const [internalLayer, setInternalLayer] = useState<number>(0);
  const [internalStream, setInternalStream] = useState<number | null>(null);

  const curLayerIdx = Math.max(0, Math.min(selectedLayer ?? internalLayer, Math.max(0, map.layers.length - 1)));
  const curStream = activeStream !== undefined ? activeStream : internalStream;
  const curLayer = map.layers[curLayerIdx] ?? null;

  const streamCount = Math.max(1, map.hc_streams);
  const peakRouted = useMemo(
    () => map.layers.reduce((m, l) => Math.max(m, l.moe_routed_experts), 0),
    [map.layers],
  );
  const peakTopK = useMemo(
    () => map.layers.reduce((m, l) => Math.max(m, l.moe_top_k), 0),
    [map.layers],
  );

  const sites = useMemo(
    () => (curLayer ? validHybridSitesForLayer(curLayer, curStream) : []),
    [curLayer, curStream],
  );

  const handleSelectLayer = (idx: number) => {
    setInternalLayer(idx);
    onSelectLayer?.(idx);
  };

  const handleSelectStream = (stream: number | null) => {
    setInternalStream(stream);
    onSelectStream?.(stream);
  };

  const moeBadgeValue =
    peakRouted > 0
      ? `${map.shared_expert_layers}L shared + ${peakRouted}E top-${peakTopK}`
      : map.shared_expert_layers > 0
        ? `${map.shared_expert_layers}L shared`
        : "Dense FFN";

  return (
    <aside className="col x3d-inspector" aria-label="Hybrid architecture anatomy inspector">
      <Title
        name="Hybrid Anatomy"
        meta={`${map.layers.length}L · ${map.period_pattern || "none"}`}
      />

      <div className="scroll x3d-dock-scroll">
        {/* 1. Architecture Summary Badges */}
        <section className="x3d-group" aria-label="Architecture summary">
          <Ruled name="Architecture Summary" meta={map.model_name} />
          <div className="x3d-pad">
            {showDemoBadge || loading ? (
              <div className="x3d-row x3d-row-wrap">
                {showDemoBadge ? (
                  <span
                    className="x3d-pill busy mono"
                    data-testid="hybrid-demo-badge"
                    title="Displaying the built-in 40-layer synthetic reference blueprint, not live model weights"
                  >
                    DEMO — 40L Hybrid Reference
                  </span>
                ) : null}
                {loading ? (
                  <span className="x3d-pill mono muted" data-testid="hybrid-loading-badge">
                    Loading model anatomy…
                  </span>
                ) : null}
              </div>
            ) : null}
            <div className="x3d-row x3d-row-wrap" role="list" aria-label="Hybrid anatomy badges">
              <span className="x3d-pill mono" role="listitem" data-badge="gdn-ssm">
                GDN/SSM: {map.n_recurrent}
              </span>
              <span className="x3d-pill x3d-gold-pill mono" role="listitem" data-badge="sparse-attn">
                SparseAttn: {map.n_sparse_attn}
              </span>
              <span className="x3d-pill mono" role="listitem" data-badge="dense-attn">
                Dense: {map.n_dense_attn}
              </span>
              <span className="x3d-pill busy mono" role="listitem" data-badge="ple">
                PLE: {map.n_ple}
              </span>
              <span className="x3d-pill mono" role="listitem" data-badge="hc-streams">
                HC streams: {map.hc_streams}
              </span>
              <span className="x3d-pill mono" role="listitem" data-badge="moe">
                Shared+Routed MoE: {moeBadgeValue}
              </span>
            </div>
          </div>
        </section>

        {/* 2. Multi-Stream Hyper-Connection Filter (`All | C0..C3`) */}
        <section className="x3d-group" aria-label="Hyper-Connection stream filter">
          <Ruled
            name="HC Stream Filter"
            meta={curStream === null ? `All (C0–C${streamCount - 1})` : `C${curStream} isolated`}
          />
          <div className="x3d-pad">
            <div className="x3d-row x3d-row-wrap" role="group" aria-label="Stream filter controls">
              <TextButton
                className="small x3d-mode-btn"
                pressed={curStream === null}
                onPress={() => handleSelectStream(null)}
              >
                All
              </TextButton>
              {Array.from({ length: streamCount }, (_, s) => (
                <TextButton
                  key={s}
                  className="small x3d-mode-btn"
                  pressed={curStream === s}
                  onPress={() => handleSelectStream(s)}
                >
                  {`C${s}`}
                </TextButton>
              ))}
            </div>
          </div>
        </section>

        {/* 3. Interactive Layer-Band Ribbon */}
        <section className="x3d-group" aria-label="Layer band ribbon">
          <Ruled name="Layer Bands" meta={`${map.layers.length} layers`} />
          <div className="x3d-pad">
            <div className="x3d-ribbon" role="listbox" aria-label="Hybrid layer bands">
              {map.layers.map((layer) => {
                const isSelected = layer.layer === curLayerIdx;
                const tag = mixerTag(layer.mixer);
                const cls = [
                  "x3d-tok",
                  layer.mixer.kind === "sparse_attn" ? "gen" : "",
                  layer.has_ple ? "div" : "",
                  isSelected ? "active" : "",
                ]
                  .filter(Boolean)
                  .join(" ");
                return (
                  <button
                    key={layer.layer}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    data-layer={layer.layer}
                    data-mixer={layer.mixer.kind}
                    className={cls}
                    onClick={() => handleSelectLayer(layer.layer)}
                  >
                    {`L${layer.layer} ${tag}${layer.has_ple ? " +PLE" : ""}`}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* 4. Selected Layer Details & Valid Hybrid Probe Sites */}
        {curLayer ? (
          <section className="x3d-group" aria-label="Selected layer anatomy">
            <Ruled name={`Layer L${curLayer.layer}`} meta={mixerTag(curLayer.mixer)} />
            <div className="x3d-pad">
              <div className="mono x3d-sel-head" data-testid="selected-layer-heading">
                {`L${curLayer.layer} · ${mixerSummary(curLayer.mixer)}`}
              </div>

              <div className="x3d-kv mono">
                <span className="muted">Mixer</span>
                <span>{mixerSummary(curLayer.mixer)}</span>
                <span className="muted">PLE</span>
                <span>{curLayer.has_ple ? "active" : "none"}</span>
                <span className="muted">HC streams</span>
                <span>
                  {curStream === null
                    ? `${curLayer.hc_streams} (C0–C${Math.max(0, curLayer.hc_streams - 1)})`
                    : `C${curStream} of ${curLayer.hc_streams}`}
                </span>
                <span className="muted">Compress</span>
                <span>{`${curLayer.compress_ratio}x`}</span>
                <span className="muted">Shared FFN</span>
                <span>{curLayer.has_shared_expert ? "backbone active" : "none"}</span>
                <span className="muted">Routed MoE</span>
                <span>
                  {curLayer.moe_routed_experts > 0
                    ? `${curLayer.moe_routed_experts} experts (top-${curLayer.moe_top_k})`
                    : "dense"}
                </span>
              </div>

              <div className="x3d-moe-rack">
                <span className="muted mono">Valid hybrid probe sites ({sites.length})</span>
                <div className="x3d-row x3d-row-wrap" role="list" aria-label="Valid hybrid sites">
                  {sites.map((site) => (
                    <button
                      key={site}
                      type="button"
                      className="x3d-epill mono"
                      onClick={() => onSelectSite?.(site)}
                    >
                      {site}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>
        ) : null}
      </div>
    </aside>
  );
}

export default HybridAnatomyPanel;
