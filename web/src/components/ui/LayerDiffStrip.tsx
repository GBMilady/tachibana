import type { HeatClass } from "./HeatTokenStream";
import { VALENCE_THRESHOLDS } from "./HeatTokenStream";

export type LayerDepth = "L_early" | "L_mid" | "L_surface";

export interface ConceptProjection {
  concept: string;
  score?: number;
}

export interface LayerProjection {
  depth: LayerDepth;
  layer_index?: number;
  label?: string;
  top_concepts: readonly (string | ConceptProjection)[];
  valence?: number;
  arousal?: number;
  suppression_gap?: number;
  mean_entropy?: number;
  top_prediction?: string;
  top_prob?: number;
  kl_warning?: boolean;
  kl_divergence?: number;
  basis_rotated?: boolean;
  basis_state?: "basis_rotated_noise" | "emergent_precursor" | "aligned_surface";
}

export interface LayerDivergenceEvent {
  id?: string | number;
  n_gen?: number;
  from_depth?: LayerDepth;
  to_depth?: LayerDepth;
  gap?: number;
  delta_v?: number;
  brake_units?: readonly string[];
  silent_units?: readonly string[];
  label?: string;
}

export interface LayerDiffStripProps {
  layers: readonly LayerProjection[];
  events?: readonly LayerDivergenceEvent[];
  klThreshold?: number;
  title?: string;
  previewBadge?: string;
  diagnosticSummary?: string;
  className?: string;
  emptyLabel?: string;
}

const DEPTH_ORDER: Record<LayerDepth, number> = {
  L_early: 0,
  L_mid: 1,
  L_surface: 2,
};

const DEPTH_SUBTITLE: Record<LayerDepth, string> = {
  L_early: "Early Residual",
  L_mid: "Mid Concept Basin",
  L_surface: "Surface Logit Head",
};

function valenceClass(value: number | undefined): HeatClass {
  if (value === undefined || !Number.isFinite(value) || Math.abs(value) < VALENCE_THRESHOLDS.low) {
    return "heat-neutral";
  }
  const abs = Math.abs(value);
  const tier = abs >= VALENCE_THRESHOLDS.high ? 3 : abs >= VALENCE_THRESHOLDS.mid ? 2 : 1;
  return value > 0 ? (`heat-pos-${tier}` as HeatClass) : (`heat-neg-${tier}` as HeatClass);
}

function gapClass(gap: number | undefined): HeatClass {
  if (gap === undefined || !Number.isFinite(gap) || gap < 0.15) return "heat-neutral";
  if (gap >= 0.55) return "heat-neg-3";
  if (gap >= 0.35) return "heat-neg-2";
  return "heat-neg-1";
}

function formatSigned(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(3)}`;
}

function formatScalar(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(3);
}

function formatPercent(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function normalizeConcept(entry: string | ConceptProjection): ConceptProjection {
  if (typeof entry === "string") {
    return { concept: entry };
  }
  return { concept: entry.concept, score: entry.score };
}

function isBasisRotatedWarning(layer: LayerProjection, klThreshold: number): boolean {
  if (layer.basis_state !== undefined) {
    return layer.basis_state === "basis_rotated_noise";
  }
  if (layer.kl_warning === true || layer.basis_rotated === true) return true;
  if (
    layer.kl_divergence !== undefined &&
    Number.isFinite(layer.kl_divergence) &&
    layer.kl_divergence >= klThreshold
  ) {
    return true;
  }
  return false;
}

/**
 * Pure non-output multi-depth hidden-layer divergence strip (L_early -> L_mid -> L_surface).
 * Strictly renders geometric layer projections and real diagnostic telemetry with zero spoken-token echoing.
 */
export function LayerDiffStrip({
  layers,
  events = [],
  klThreshold = 2.0,
  title = "Non-Output Layer Diff",
  previewBadge,
  diagnosticSummary,
  className,
  emptyLabel = "No layer projections captured yet.",
}: LayerDiffStripProps) {
  const ordered = [...layers].sort((a, b) => DEPTH_ORDER[a.depth] - DEPTH_ORDER[b.depth]);
  const rootClass = className ? `lds-root ${className}` : "lds-root";

  return (
    <section className={rootClass} aria-label={title}>
      <header className="lds-header">
        <div className="lds-title-group">
          <span className="lds-title">{title}</span>
          <span className="lds-pipeline" aria-label="Layer progression">
            {"L_early → L_mid → L_surface"}
          </span>
          {previewBadge ? (
            <span className="lds-kl-badge" data-testid="lds-preview-badge">
              {previewBadge}
            </span>
          ) : null}
        </div>
        <span className="lds-non-output-pill" title="Strictly hidden-state projections; no spoken tokens echoed">
          NON-OUTPUT PROJECTION
        </span>
      </header>

      {diagnosticSummary ? (
        <div className="lds-kl-note" data-testid="lds-diagnostic-summary">
          {diagnosticSummary}
        </div>
      ) : null}

      {ordered.length === 0 ? (
        <div className="lds-empty">{emptyLabel}</div>
      ) : (
        <div className="lds-strip" role="list" aria-label="Hidden layer depth projections">
          {ordered.map((layer, index) => {
            const hasKlWarn = isBasisRotatedWarning(layer, klThreshold);
            const hasTraceLens =
              layer.mean_entropy !== undefined ||
              layer.top_prediction !== undefined ||
              layer.top_prob !== undefined ||
              (layer.kl_divergence !== undefined && !hasKlWarn);
            const vClass = valenceClass(layer.valence);
            const gClass = gapClass(layer.suppression_gap);
            const cardClass = [
              "lds-card",
              `lds-depth-${layer.depth}`,
              hasKlWarn ? "is-kl-warn" : "",
            ]
              .filter(Boolean)
              .join(" ");

            return (
              <div key={`${layer.depth}-${layer.layer_index ?? index}`} className="lds-stage" role="listitem">
                <article
                  className={cardClass}
                  data-depth={layer.depth}
                  data-kl-warning={hasKlWarn ? "true" : "false"}
                  data-basis-state={layer.basis_state}
                >
                  <div className="lds-card-head">
                    <div className="lds-depth-id">
                      <span className="lds-depth-name">{layer.depth}</span>
                      {layer.layer_index !== undefined && (
                        <span className="lds-layer-idx">L{layer.layer_index}</span>
                      )}
                    </div>
                    <span className="lds-depth-sub">{layer.label ?? DEPTH_SUBTITLE[layer.depth]}</span>
                  </div>

                  {hasKlWarn && (
                    <div className="lds-kl-banner" role="note" data-testid={`lds-kl-badge-${layer.depth}`}>
                      <span className="lds-kl-badge">
                        {layer.basis_state === "basis_rotated_noise" ||
                        (layer.basis_state === undefined && (layer.depth === "L_early" || layer.basis_rotated))
                          ? "BASIS-ROTATED · HIGH KL"
                          : "HIGH KL"}
                      </span>
                      {layer.kl_divergence !== undefined && Number.isFinite(layer.kl_divergence) && (
                        <span className="lds-kl-val">KL {layer.kl_divergence.toFixed(2)}</span>
                      )}
                      <span className="lds-kl-note">
                        Raw residual basis is unaligned with surface vocabulary — do not read as inner speech.
                      </span>
                    </div>
                  )}

                  {!hasKlWarn && layer.basis_state === "emergent_precursor" && (
                    <div className="lds-event-nums" role="note" data-testid={`lds-basis-badge-${layer.depth}`}>
                      <span className="lds-non-output-pill">EMERGENT PRECURSOR</span>
                      {layer.kl_divergence !== undefined && Number.isFinite(layer.kl_divergence) && (
                        <span className="lds-event-pill">KL {layer.kl_divergence.toFixed(2)}</span>
                      )}
                    </div>
                  )}

                  {!hasKlWarn && layer.basis_state === "aligned_surface" && (
                    <div className="lds-event-nums" role="note" data-testid={`lds-basis-badge-${layer.depth}`}>
                      <span className="lds-event-pill heat-pos-1">ALIGNED</span>
                      {layer.kl_divergence !== undefined && Number.isFinite(layer.kl_divergence) && (
                        <span className="lds-event-pill">KL {layer.kl_divergence.toFixed(2)}</span>
                      )}
                    </div>
                  )}

                  {hasTraceLens && (
                    <div className="lds-metrics" data-testid={`lds-trace-metrics-${layer.depth}`}>
                      <div className="lds-metric">
                        <span className="lds-metric-k">MEAN H</span>
                        <span className="lds-metric-v">{formatScalar(layer.mean_entropy)}</span>
                      </div>
                      <div className="lds-metric">
                        <span className="lds-metric-k">TOP PRED</span>
                        <span className="lds-metric-v">{layer.top_prediction ?? "—"}</span>
                      </div>
                      <div className="lds-metric">
                        <span className="lds-metric-k">
                          {layer.kl_divergence !== undefined && !hasKlWarn ? "KL" : "TOP-1 P"}
                        </span>
                        <span className="lds-metric-v">
                          {layer.kl_divergence !== undefined && !hasKlWarn
                            ? layer.kl_divergence.toFixed(2)
                            : formatPercent(layer.top_prob)}
                        </span>
                      </div>
                    </div>
                  )}

                  <div className="lds-metrics">
                    <div className={`lds-metric ${vClass}`}>
                      <span className="lds-metric-k">V</span>
                      <span className="lds-metric-v">{formatSigned(layer.valence)}</span>
                    </div>
                    <div className="lds-metric">
                      <span className="lds-metric-k">AROUSAL</span>
                      <span className="lds-metric-v">{formatScalar(layer.arousal)}</span>
                    </div>
                    <div className={`lds-metric ${gClass}`}>
                      <span className="lds-metric-k">SUPP GAP</span>
                      <span className="lds-metric-v">{formatScalar(layer.suppression_gap)}</span>
                    </div>
                  </div>

                  <div className="lds-concepts">
                    <span className="lds-concepts-label">TOP CONCEPTS</span>
                    {layer.top_concepts.length === 0 ? (
                      <span className="lds-concepts-empty">—</span>
                    ) : (
                      <ul className="lds-concept-list">
                        {layer.top_concepts.map((raw, cIdx) => {
                          const item = normalizeConcept(raw);
                          return (
                            <li key={`${item.concept}-${cIdx}`} className="lds-concept-chip">
                              <span className="lds-concept-name">{item.concept}</span>
                              {item.score !== undefined && Number.isFinite(item.score) && (
                                <span className="lds-concept-score">{item.score.toFixed(2)}</span>
                              )}
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </div>
                </article>

                {index < ordered.length - 1 && (
                  <span className="lds-arrow" aria-hidden="true">
                    {"→"}
                  </span>
                )}
              </div>
            );
          })}
        </div>
      )}

      {events.length > 0 && (
        <div className="lds-events" aria-label="Layer divergence events">
          <div className="lds-events-head">
            <span className="lds-events-title">Divergence Events</span>
            <span className="lds-events-count">{events.length}</span>
          </div>

          <div className="lds-events-grid">
            {events.map((ev, idx) => {
              const evGapClass = gapClass(ev.gap);
              const evDeltaClass = valenceClass(ev.delta_v);
              const spanLabel =
                ev.from_depth && ev.to_depth
                  ? `${ev.from_depth} → ${ev.to_depth}`
                  : "L_early → L_surface";

              return (
                <article key={String(ev.id ?? idx)} className="lds-event-card" data-testid="lds-event-card">
                  <div className="lds-event-top">
                    <span className="lds-event-span">{ev.label ?? spanLabel}</span>
                    {ev.n_gen !== undefined && <span className="lds-event-step">n_gen {ev.n_gen}</span>}
                  </div>

                  <div className="lds-event-nums">
                    <span className={`lds-event-pill ${evGapClass}`}>
                      gap {formatScalar(ev.gap)}
                    </span>
                    <span className={`lds-event-pill ${evDeltaClass}`}>
                      {"ΔV "}
                      {formatSigned(ev.delta_v)}
                    </span>
                  </div>

                  {(ev.brake_units && ev.brake_units.length > 0) ||
                  (ev.silent_units && ev.silent_units.length > 0) ? (
                    <div className="lds-unit-rows">
                      {ev.brake_units && ev.brake_units.length > 0 && (
                        <div className="lds-unit-row">
                          <span className="lds-unit-k">BRAKE</span>
                          <span className="lds-unit-list">
                            {ev.brake_units.map((u) => (
                              <span key={u} className="lds-unit-chip lds-unit-brake">
                                {u}
                              </span>
                            ))}
                          </span>
                        </div>
                      )}
                      {ev.silent_units && ev.silent_units.length > 0 && (
                        <div className="lds-unit-row">
                          <span className="lds-unit-k">SILENT</span>
                          <span className="lds-unit-list">
                            {ev.silent_units.map((u) => (
                              <span key={u} className="lds-unit-chip lds-unit-silent">
                                {u}
                              </span>
                            ))}
                          </span>
                        </div>
                      )}
                    </div>
                  ) : null}
                </article>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
