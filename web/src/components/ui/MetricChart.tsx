// Strict-CSP interactive pure-SVG charts (line/area curves and comparison bar charts).
// Zero inline style attributes beyond `vars(...)`, 100% theme CSS variables, crisp hover
// crosshair tooltips, gridlines, and multi-series legends.

import { useMemo, useState } from "react";

export type ChartTone = "accent" | "fp32" | "n64" | "good" | "warn" | "error";

export interface LineSeries {
  id: string;
  label: string;
  tone: ChartTone;
  points: { x: number; y: number; label?: string }[];
}

export function LineChart({
  title,
  series,
  xLabel,
  yLabel,
  height = 148,
  formatX = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(2)),
  formatY = (v) => (Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(1) : v.toFixed(3)),
}: {
  title?: string;
  series: LineSeries[];
  xLabel?: string;
  yLabel?: string;
  height?: number;
  formatX?: (v: number) => string;
  formatY?: (v: number) => string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 380;
  const H = height;
  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const { xs, minX, maxX, minY, maxY } = useMemo(() => {
    const allPts = series.flatMap((s) => s.points);
    if (allPts.length === 0) {
      return { xs: [] as number[], minX: 0, maxX: 1, minY: 0, maxY: 1 };
    }
    const uniqX = Array.from(new Set(allPts.map((p) => p.x))).sort((a, b) => a - b);
    let loX = Infinity;
    let hiX = -Infinity;
    let loY = Infinity;
    let hiY = -Infinity;
    for (const p of allPts) {
      if (p.x < loX) loX = p.x;
      if (p.x > hiX) hiX = p.x;
      if (p.y < loY) loY = p.y;
      if (p.y > hiY) hiY = p.y;
    }
    if (loX === hiX) {
      loX -= 1;
      hiX += 1;
    }
    if (loY === hiY) {
      loY = Math.min(0, loY);
      hiY = hiY === 0 ? 1 : hiY * 1.15;
    }
    const padRange = (hiY - loY) * 0.08;
    return { xs: uniqX, minX: loX, maxX: hiX, minY: Math.max(0, loY - padRange), maxY: hiY + padRange };
  }, [series]);

  if (xs.length === 0) return null;

  const sx = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW;
  const sy = (y: number) => padT + (1 - (y - minY) / (maxY - minY)) * plotH;
  const yTicks = [minY, (minY + maxY) * 0.5, maxY];
  const xTicks = xs.length <= 4 ? xs : [xs[0]!, xs[Math.floor(xs.length / 2)]!, xs[xs.length - 1]!];

  const activeX = hoverIdx !== null && xs[hoverIdx] !== undefined ? xs[hoverIdx]! : null;

  return (
    <figure className="mchart" aria-label={title ?? "Metric line chart"}>
      {title || series.length > 1 ? (
        <div className="mchart-head">
          {title ? <span className="mchart-title">{title}</span> : null}
          <span className="mchart-legend">
            {series.map((s) => (
              <span key={s.id} className={`mchart-leg-item tone-${s.tone}`}>
                <span className="mchart-dot" aria-hidden="true" />
                {s.label}
              </span>
            ))}
          </span>
        </div>
      ) : null}

      <svg className="mchart-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? "Line chart"}>
        {yTicks.map((t, i) => {
          const y = sy(t);
          return (
            <g key={i}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} className="mchart-grid" />
              <text x={padL - 5} y={y + 3} textAnchor="end" className="mchart-tick">
                {formatY(t)}
              </text>
            </g>
          );
        })}

        {xTicks.map((t, i) => (
          <text key={i} x={sx(t)} y={H - 6} textAnchor="middle" className="mchart-tick">
            {formatX(t)}
          </text>
        ))}

        {yLabel ? (
          <text x={padL + 4} y={padT + 9} className="mchart-axis-lbl">
            {yLabel}
          </text>
        ) : null}
        {xLabel ? (
          <text x={W - padR} y={H - 6} textAnchor="end" className="mchart-axis-lbl">
            {xLabel}
          </text>
        ) : null}

        {series.map((s) => {
          const sorted = [...s.points].sort((a, b) => a.x - b.x);
          const d = sorted.map((p, idx) => `${idx === 0 ? "M" : "L"} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(" ");
          const area =
            sorted.length >= 2
              ? `${d} L ${sx(sorted[sorted.length - 1]!.x).toFixed(1)} ${(padT + plotH).toFixed(1)} L ${sx(sorted[0]!.x).toFixed(1)} ${(padT + plotH).toFixed(1)} Z`
              : "";
          return (
            <g key={s.id} className={`tone-${s.tone}`}>
              {area ? <path d={area} className="mchart-area" /> : null}
              <path d={d} className="mchart-line" />
              {sorted.map((p, pi) => (
                <circle
                  key={pi}
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={activeX === p.x ? 3.8 : 2.3}
                  className="mchart-pt"
                />
              ))}
            </g>
          );
        })}

        {activeX !== null ? (
          <line x1={sx(activeX)} y1={padT} x2={sx(activeX)} y2={padT + plotH} className="mchart-cross" />
        ) : null}

        {xs.map((x, idx) => {
          const cx = sx(x);
          const prev = idx > 0 ? sx(xs[idx - 1]!) : padL;
          const next = idx < xs.length - 1 ? sx(xs[idx + 1]!) : W - padR;
          const rx = idx === 0 ? padL : (prev + cx) / 2;
          const rw = (idx === xs.length - 1 ? W - padR : (cx + next) / 2) - rx;
          return (
            <rect
              key={idx}
              x={rx}
              y={padT}
              width={Math.max(4, rw)}
              height={plotH}
              className="mchart-hit"
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
            />
          );
        })}
      </svg>

      {activeX !== null ? (
        <div className="mchart-tip mono">
          <span className="muted">x={formatX(activeX)}</span>
          {series.map((s) => {
            const pt = s.points.find((p) => p.x === activeX);
            if (!pt) return null;
            return (
              <span key={s.id} className={`tone-${s.tone}`}>
                {s.label}: {formatY(pt.y)}
                {pt.label ? ` (${pt.label})` : ""}
              </span>
            );
          })}
        </div>
      ) : null}
    </figure>
  );
}

export interface BarDatum {
  id: string;
  label: string;
  sublabel?: string;
  value: number;
  tone: ChartTone;
}

export function HorizontalBarChart({
  title,
  items,
  unit = "",
  lowerIsBetter = false,
  formatValue = (v) => v.toFixed(4),
}: {
  title?: string;
  items: BarDatum[];
  unit?: string;
  lowerIsBetter?: boolean;
  formatValue?: (v: number) => string;
}) {
  const [hoverId, setHoverId] = useState<string | null>(null);
  const maxVal = useMemo(() => Math.max(1e-9, ...items.map((it) => it.value)), [items]);
  const bestVal = useMemo(
    () => (items.length ? (lowerIsBetter ? Math.min(...items.map((i) => i.value)) : Math.max(...items.map((i) => i.value))) : 0),
    [items, lowerIsBetter],
  );

  if (items.length === 0) return null;

  const rowH = 22;
  const W = 520;
  const labelW = 190;
  const valW = 76;
  const barW = W - labelW - valW - 12;
  const H = items.length * rowH + 8;

  return (
    <figure className="mchart" aria-label={title ?? "Comparison bar chart"}>
      {title ? (
        <div className="mchart-head">
          <span className="mchart-title">{title}</span>
          <span className="faint mono">{lowerIsBetter ? "lower is better" : "higher is better"}</span>
        </div>
      ) : null}
      <svg className="mchart-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? "Bar chart"}>
        {items.map((it, idx) => {
          const y = 4 + idx * rowH;
          const w = Math.max(2, (it.value / maxVal) * barW);
          const isBest = Math.abs(it.value - bestVal) < 1e-9;
          const isHover = hoverId === it.id;
          return (
            <g
              key={it.id}
              className={`mchart-bar-row tone-${it.tone} ${isHover ? "hover" : ""}`}
              onMouseEnter={() => setHoverId(it.id)}
              onMouseLeave={() => setHoverId(null)}
            >
              <text x={labelW - 8} y={y + 14} textAnchor="end" className="mchart-bar-lbl">
                {it.label.length > 28 ? `${it.label.slice(0, 27)}…` : it.label}
              </text>
              <rect x={labelW} y={y + 4} width={barW} height={12} rx={2} className="mchart-bar-track" />
              <rect x={labelW} y={y + 4} width={w} height={12} rx={2} className={`mchart-bar-fill ${isBest ? "best" : ""}`} />
              <text x={labelW + barW + 8} y={y + 14} className="mchart-bar-val">
                {formatValue(it.value)}
                {unit}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
