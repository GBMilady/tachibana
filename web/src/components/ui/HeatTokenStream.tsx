import { memo, useCallback, useRef, useState } from "react";
import type { KeyboardEvent } from "react";

export type HeatMode = "valence" | "turbulence" | "confidence";

export type HeatClass =
  | "heat-pos-3"
  | "heat-pos-2"
  | "heat-pos-1"
  | "heat-neutral"
  | "heat-neg-1"
  | "heat-neg-2"
  | "heat-neg-3";

export interface HeatToken {
  id: number | string;
  text: string;
  n_gen: number;
  turn_id?: number | string;
  in_think?: boolean;
  valence?: number;
  turbulence?: number;
  confidence?: number;
  suppression_gap?: number;
  top_concept?: string;
}

export interface HeatTokenStreamProps {
  tokens: readonly HeatToken[];
  mode?: HeatMode;
  onModeChange?: (mode: HeatMode) => void;
  onSelectToken?: (token: HeatToken, index: number) => void;
  selectedIndex?: number;
  title?: string;
  previewBadge?: string;
  className?: string;
  emptyLabel?: string;
}

/** Live-calibrated valence magnitude thresholds (min 0.022 so real probe telemetry tints cleanly). */
export const VALENCE_THRESHOLDS = {
  low: 0.022,
  mid: 0.055,
  high: 0.12,
} as const;

export const TURBULENCE_THRESHOLDS = {
  low: 0.15,
  mid: 0.35,
  high: 0.65,
} as const;

export const CONFIDENCE_THRESHOLDS = {
  negHigh: 0.2,
  negMid: 0.35,
  negLow: 0.45,
  posLow: 0.6,
  posMid: 0.75,
  posHigh: 0.9,
} as const;

const MODES: readonly { id: HeatMode; label: string }[] = [
  { id: "valence", label: "Valence" },
  { id: "turbulence", label: "Turbulence" },
  { id: "confidence", label: "Confidence" },
];

export function classifyHeat(token: HeatToken, mode: HeatMode): HeatClass {
  if (mode === "valence") {
    const v = token.valence;
    if (v === undefined || !Number.isFinite(v)) return "heat-neutral";
    const abs = Math.abs(v);
    if (abs < VALENCE_THRESHOLDS.low) return "heat-neutral";
    const tier = abs >= VALENCE_THRESHOLDS.high ? 3 : abs >= VALENCE_THRESHOLDS.mid ? 2 : 1;
    return v > 0 ? (`heat-pos-${tier}` as HeatClass) : (`heat-neg-${tier}` as HeatClass);
  }

  if (mode === "turbulence") {
    const t = token.turbulence;
    if (t === undefined || !Number.isFinite(t) || t < TURBULENCE_THRESHOLDS.low) return "heat-neutral";
    if (t >= TURBULENCE_THRESHOLDS.high) return "heat-neg-3";
    if (t >= TURBULENCE_THRESHOLDS.mid) return "heat-neg-2";
    return "heat-neg-1";
  }

  const c = token.confidence;
  if (c === undefined || !Number.isFinite(c)) return "heat-neutral";
  if (c >= CONFIDENCE_THRESHOLDS.posHigh) return "heat-pos-3";
  if (c >= CONFIDENCE_THRESHOLDS.posMid) return "heat-pos-2";
  if (c >= CONFIDENCE_THRESHOLDS.posLow) return "heat-pos-1";
  if (c <= CONFIDENCE_THRESHOLDS.negHigh) return "heat-neg-3";
  if (c <= CONFIDENCE_THRESHOLDS.negMid) return "heat-neg-2";
  if (c <= CONFIDENCE_THRESHOLDS.negLow) return "heat-neg-1";
  return "heat-neutral";
}

function isTurnBoundary(tokens: readonly HeatToken[], index: number): boolean {
  if (index <= 0) return false;
  const curr = tokens[index];
  const prev = tokens[index - 1];
  if (!curr || !prev) return false;
  if (curr.n_gen === 1) return true;
  if (curr.turn_id !== undefined && curr.turn_id !== prev.turn_id) return true;
  return false;
}

function formatGlyph(text: string): string {
  if (text.length === 0) return "∅";
  return text
    .replace(/\r/g, "\\r")
    .replace(/\n/g, "↵")
    .replace(/\t/g, "⇥")
    .replace(/^ +| +$/g, (spaces) => "␣".repeat(spaces.length));
}

function formatSigned(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(3)}`;
}

function formatMetric(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(3);
}

interface HeatTokenSpanProps {
  tok: HeatToken;
  index: number;
  heatClass: HeatClass;
  isSelected: boolean;
  showDivider: boolean;
  onHoverIndex: (index: number) => void;
  onSelectIndex: (index: number) => void;
}

const HeatTokenSpan = memo(function HeatTokenSpan({
  tok,
  index,
  heatClass,
  isSelected,
  showDivider,
  onHoverIndex,
  onSelectIndex,
}: HeatTokenSpanProps) {
  const tokenClass = [
    "hts-tok",
    heatClass,
    tok.in_think ? "hts-tok-think" : "",
    isSelected ? "is-selected" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const handleKeyDown = (event: KeyboardEvent<HTMLSpanElement>) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSelectIndex(index);
    }
  };

  return (
    <span className="hts-slot">
      {showDivider && (
        <span
          className="hts-turn-divider"
          role="separator"
          aria-label={tok.turn_id !== undefined ? `New turn ${String(tok.turn_id)}` : "New turn"}
        >
          {"──── NEW TURN ────"}
        </span>
      )}
      <span
        role="button"
        tabIndex={0}
        className={tokenClass}
        data-token-index={index}
        data-n-gen={tok.n_gen}
        data-heat={heatClass}
        aria-pressed={isSelected}
        onMouseEnter={() => onHoverIndex(index)}
        onFocus={() => onHoverIndex(index)}
        onClick={() => onSelectIndex(index)}
        onKeyDown={handleKeyDown}
      >
        {tok.text}
      </span>
    </span>
  );
});

interface HeatTokenListProps {
  tokens: readonly HeatToken[];
  activeMode: HeatMode;
  selectedIndex: number | null;
  emptyLabel: string;
  onHoverIndex: (index: number) => void;
  onSelectIndex: (index: number) => void;
}

/** Memoized token stream list: hover changes in the parent inspector never re-render token spans. */
const HeatTokenList = memo(function HeatTokenList({
  tokens,
  activeMode,
  selectedIndex,
  emptyLabel,
  onHoverIndex,
  onSelectIndex,
}: HeatTokenListProps) {
  if (tokens.length === 0) {
    return <span className="hts-empty">{emptyLabel}</span>;
  }
  return (
    <>
      {tokens.map((tok, index) => (
        <HeatTokenSpan
          key={`${String(tok.id)}-${index}`}
          tok={tok}
          index={index}
          heatClass={classifyHeat(tok, activeMode)}
          isSelected={selectedIndex === index}
          showDivider={isTurnBoundary(tokens, index)}
          onHoverIndex={onHoverIndex}
          onSelectIndex={onSelectIndex}
        />
      ))}
    </>
  );
});

export function HeatTokenStream({
  tokens,
  mode,
  onModeChange,
  onSelectToken,
  selectedIndex,
  title = "Live Token Heat Stream",
  previewBadge,
  className,
  emptyLabel = "No generated tokens yet.",
}: HeatTokenStreamProps) {
  const [activeMode, setActiveMode] = useState<HeatMode>(mode ?? "valence");
  const [lastPropMode, setLastPropMode] = useState<HeatMode | undefined>(mode);
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [internalSelected, setInternalSelected] = useState<number | null>(null);

  if (mode !== lastPropMode) {
    setLastPropMode(mode);
    if (mode !== undefined) {
      setActiveMode(mode);
    }
  }

  const tokensRef = useRef(tokens);
  tokensRef.current = tokens;
  const onSelectRef = useRef(onSelectToken);
  onSelectRef.current = onSelectToken;
  const controlledSelectRef = useRef(selectedIndex !== undefined);
  controlledSelectRef.current = selectedIndex !== undefined;

  const effectiveSelected = selectedIndex !== undefined ? selectedIndex : internalSelected;
  const inspectedIndex = hoveredIndex !== null ? hoveredIndex : effectiveSelected;
  const inspectedToken =
    inspectedIndex !== null && inspectedIndex >= 0 && inspectedIndex < tokens.length
      ? tokens[inspectedIndex]
      : null;

  const handleModeChange = (next: HeatMode) => {
    setActiveMode(next);
    onModeChange?.(next);
  };

  const handleHoverIndex = useCallback((index: number) => {
    setHoveredIndex(index);
  }, []);

  const handleSelectIndex = useCallback((index: number) => {
    const tok = tokensRef.current[index];
    if (!tok) return;
    if (!controlledSelectRef.current) {
      setInternalSelected(index);
    }
    onSelectRef.current?.(tok, index);
  }, []);

  const handleFlowLeave = useCallback(() => {
    setHoveredIndex(null);
  }, []);

  const rootClass = className ? `hts-root ${className}` : "hts-root";

  return (
    <section className={rootClass} data-heat-mode={activeMode} aria-label={title}>
      <header className="hts-header">
        <div className="hts-title-group">
          <span className="hts-title">{title}</span>
          <span className="hts-count">{tokens.length} tok</span>
          {previewBadge ? (
            <span className="hts-insp-tag" data-testid="hts-preview-badge">
              {previewBadge}
            </span>
          ) : null}
        </div>

        <div className="hts-controls">
          <div className="hts-mode-group" role="group" aria-label="Heat shading mode">
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                className="hts-mode-btn"
                aria-pressed={activeMode === m.id}
                onClick={() => handleModeChange(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="hts-legend" aria-hidden="true">
            <span className="hts-swatch heat-neg-3" />
            <span className="hts-swatch heat-neg-2" />
            <span className="hts-swatch heat-neg-1" />
            <span className="hts-swatch heat-neutral" />
            <span className="hts-swatch heat-pos-1" />
            <span className="hts-swatch heat-pos-2" />
            <span className="hts-swatch heat-pos-3" />
          </div>
        </div>
      </header>

      <div
        className="hts-flow"
        role="region"
        aria-label="Heat-shaded token stream"
        onMouseLeave={handleFlowLeave}
      >
        <HeatTokenList
          tokens={tokens}
          activeMode={activeMode}
          selectedIndex={effectiveSelected}
          emptyLabel={emptyLabel}
          onHoverIndex={handleHoverIndex}
          onSelectIndex={handleSelectIndex}
        />
      </div>

      <footer className="hts-inspector" aria-live="polite" aria-label="Token telemetry inspector">
        {inspectedToken ? (
          <div className="hts-inspector-grid">
            <div className="hts-insp-glyph-cell">
              <span className="hts-insp-label">GLYPH</span>
              <code className="hts-insp-glyph" data-testid="hts-insp-glyph">
                {formatGlyph(inspectedToken.text)}
              </code>
              {inspectedToken.in_think && <span className="hts-insp-tag">THINK</span>}
              {inspectedToken.turn_id !== undefined && (
                <span className="hts-insp-tag">T{String(inspectedToken.turn_id)}</span>
              )}
            </div>

            <div className="hts-insp-metric">
              <span className="hts-insp-label">n_gen</span>
              <span className="hts-insp-val" data-testid="hts-insp-ngen">
                {inspectedToken.n_gen}
              </span>
            </div>

            <div className="hts-insp-metric">
              <span className="hts-insp-label">V</span>
              <span className="hts-insp-val" data-testid="hts-insp-valence">
                {formatSigned(inspectedToken.valence)}
              </span>
            </div>

            <div className="hts-insp-metric" title="Normalized token entropy (H / ln V)">
              <span className="hts-insp-label">TURB</span>
              <span className="hts-insp-val" data-testid="hts-insp-turbulence">
                {formatMetric(inspectedToken.turbulence)}
              </span>
            </div>

            <div className="hts-insp-metric" title="Top-1 token probability / exp(logprob)">
              <span className="hts-insp-label">CONF</span>
              <span className="hts-insp-val" data-testid="hts-insp-confidence">
                {formatMetric(inspectedToken.confidence)}
              </span>
            </div>

            <div className="hts-insp-metric">
              <span className="hts-insp-label">SUPP GAP</span>
              <span className="hts-insp-val" data-testid="hts-insp-suppression">
                {formatMetric(inspectedToken.suppression_gap)}
              </span>
            </div>

            <div className="hts-insp-concept">
              <span className="hts-insp-label">TOP CONCEPT</span>
              <span className="hts-insp-concept-val" data-testid="hts-insp-concept">
                {inspectedToken.top_concept ?? "—"}
              </span>
            </div>
          </div>
        ) : (
          <div className="hts-inspector-idle">
            Hover or click any token in the stream to inspect per-token telemetry (n_gen, V, TURB, CONF, suppression gap, top concept).
          </div>
        )}
      </footer>
    </section>
  );
}
