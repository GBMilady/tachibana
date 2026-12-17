// Interactive scientific charts (line/area curves and comparison horizontal bar charts).
// Renders via lazy-loaded ECharts 6 Canvas with zoom/pan, linear/log Y toggle, reset zoom,
// and 2x PNG export, degrading cleanly to strict-CSP pure SVG when Canvas is unavailable.

import { useCallback, useMemo, useRef, useState } from "react";
import type { ECElementEvent, EChartsCoreOption } from "echarts/core";
import { canUseCanvas, EChartCanvas } from "./EChartCanvas";
import type { ChartTheme, EChartCanvasHandle } from "./EChartCanvas";
import "../../styles/views-charts.css";

export type ChartTone = "accent" | "fp32" | "n64" | "good" | "warn" | "error";

export interface LineSeries {
  id: string;
  label: string;
  tone: ChartTone;
  points: { x: number; y: number; label?: string }[];
}

function toneColor(theme: ChartTheme, tone: ChartTone): string {
  switch (tone) {
    case "accent":
      return theme.accent;
    case "fp32":
      return theme.fp32;
    case "n64":
      return theme.n64;
    case "good":
      return theme.good;
    case "warn":
      return theme.warn;
    case "error":
      return theme.error;
  }
}

function safeSlug(title: string | undefined, fallback: string): string {
  const clean = (title ?? fallback)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return clean || fallback;
}

export function LineChart({
  title,
  series,
  xLabel,
  yLabel,
  height = 148,
  formatX = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(2)),
  formatY = (v) => (Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(1) : v.toFixed(3)),
  onPointClick,
}: {
  title?: string;
  series: LineSeries[];
  xLabel?: string;
  yLabel?: string;
  height?: number;
  formatX?: (v: number) => string;
  formatY?: (v: number) => string;
  onPointClick?: (point: { seriesId: string; x: number; y: number; label?: string }) => void;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [yScale, setYScale] = useState<"linear" | "log">("linear");
  const [exported, setExported] = useState(false);
  const chartRef = useRef<EChartCanvasHandle | null>(null);
  const canvasActive = useMemo(() => canUseCanvas(), []);

  const W = 380;
  const H = height;
  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const { xs, minX, maxX, minY, maxY, logFloor, hasPositiveY, maxPoints } = useMemo(() => {
    const allPts = series.flatMap((s) => s.points);
    if (allPts.length === 0) {
      return {
        xs: [] as number[],
        minX: 0,
        maxX: 1,
        minY: 0,
        maxY: 1,
        logFloor: 1e-6,
        hasPositiveY: false,
        maxPoints: 0,
      };
    }
    const uniqX = Array.from(new Set(allPts.map((p) => p.x))).sort((a, b) => a - b);
    let loX = Infinity;
    let hiX = -Infinity;
    let loY = Infinity;
    let hiY = -Infinity;
    let minPos = Infinity;
    for (const p of allPts) {
      if (p.x < loX) loX = p.x;
      if (p.x > hiX) hiX = p.x;
      if (p.y < loY) loY = p.y;
      if (p.y > hiY) hiY = p.y;
      if (p.y > 0 && p.y < minPos) minPos = p.y;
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
    const floor = Number.isFinite(minPos) ? Math.min(1e-4, minPos * 0.25) : 1e-6;
    const longest = Math.max(uniqX.length, ...series.map((s) => s.points.length));
    return {
      xs: uniqX,
      minX: loX,
      maxX: hiX,
      minY: loY < 0 ? loY - padRange : Math.max(0, loY - padRange),
      maxY: hiY + padRange,
      logFloor: floor,
      hasPositiveY: Number.isFinite(minPos),
      maxPoints: longest,
    };
  }, [series]);

  const effectiveScale: "linear" | "log" = yScale === "log" && hasPositiveY ? "log" : "linear";
  const showSlider = maxPoints >= 6;

  const buildOption = useCallback(
    (theme: ChartTheme): EChartsCoreOption => {
      const isLog = effectiveScale === "log";
      const seriesList = series.map((s) => {
        const color = toneColor(theme, s.tone);
        const sorted = [...s.points].sort((a, b) => a.x - b.x);
        return {
          id: s.id,
          name: s.label,
          type: "line",
          showSymbol: sorted.length <= 48,
          symbolSize: 5,
          smooth: false,
          lineStyle: { color, width: 2 },
          itemStyle: { color, borderColor: theme.surface, borderWidth: 1 },
          areaStyle: { color, opacity: 0.12 },
          data: sorted.map((p) => ({
            value: [p.x, isLog ? Math.max(logFloor, p.y) : p.y],
            rawY: p.y,
            pointLabel: p.label,
            seriesId: s.id,
          })),
        };
      });

      const dataZoom: Record<string, unknown>[] = [
        { type: "inside", xAxisIndex: 0, filterMode: "none" },
      ];
      if (showSlider) {
        dataZoom.push({
          type: "slider",
          xAxisIndex: 0,
          filterMode: "none",
          height: 16,
          bottom: 4,
          borderColor: theme.rule,
          backgroundColor: theme.surface,
          fillerColor: theme.sel,
          handleStyle: { color: theme.accent, borderColor: theme.accent },
          dataBackground: {
            lineStyle: { color: theme.faint, width: 1 },
            areaStyle: { color: theme.raised, opacity: 0.5 },
          },
          textStyle: { color: theme.muted, fontFamily: theme.monoFont, fontSize: 10 },
        });
      }

      return {
        animation: false,
        backgroundColor: "transparent",
        textStyle: { color: theme.text, fontFamily: theme.monoFont, fontSize: 10 },
        grid: {
          left: 52,
          right: 16,
          top: yLabel ? 22 : 14,
          bottom: showSlider ? 42 : xLabel ? 28 : 22,
          containLabel: false,
        },
        tooltip: {
          trigger: "axis",
          renderMode: "richText",
          confine: true,
          backgroundColor: theme.raised,
          borderColor: theme.rule,
          borderWidth: 1,
          textStyle: { color: theme.text, fontFamily: theme.monoFont, fontSize: 11 },
          axisPointer: {
            type: "cross",
            lineStyle: { color: theme.muted, type: "dashed" },
            crossStyle: { color: theme.muted, type: "dashed" },
            label: { backgroundColor: theme.sel, color: theme.text, fontFamily: theme.monoFont, fontSize: 10 },
          },
          formatter: (params: unknown) => {
            const items = Array.isArray(params) ? params : [params];
            if (!items.length) return "";
            const first = items[0] as { value?: unknown; data?: { rawY?: number; pointLabel?: string } };
            const xVal = Array.isArray(first?.value) ? Number(first.value[0]) : 0;
            const lines = [`x = ${formatX(xVal)}`];
            for (const raw of items) {
              const item = raw as { seriesName?: string; value?: unknown; data?: { rawY?: number; pointLabel?: string } };
              const rawY = item.data?.rawY ?? (Array.isArray(item.value) ? Number(item.value[1]) : Number(item.value));
              const note = item.data?.pointLabel ? ` (${item.data.pointLabel})` : "";
              lines.push(`${item.seriesName ?? ""}: ${formatY(rawY)}${note}`);
            }
            return lines.join("\n");
          },
        },
        xAxis: {
          type: "value",
          name: xLabel ?? "",
          nameLocation: "end",
          nameGap: 6,
          nameTextStyle: { color: theme.muted, fontFamily: theme.monoFont, fontSize: 10 },
          min: minX,
          max: maxX,
          axisLine: { lineStyle: { color: theme.rule } },
          axisTick: { lineStyle: { color: theme.rule } },
          axisLabel: {
            color: theme.faint,
            fontFamily: theme.monoFont,
            fontSize: 10,
            formatter: (v: number) => formatX(v),
          },
          splitLine: { lineStyle: { color: theme.rule, type: "dashed", opacity: 0.65 } },
        },
        yAxis: {
          type: isLog ? "log" : "value",
          name: yLabel ?? "",
          nameTextStyle: { color: theme.muted, fontFamily: theme.monoFont, fontSize: 10, align: "left" },
          min: isLog ? logFloor : minY,
          max: isLog ? Math.max(logFloor * 10, maxY) : maxY,
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: {
            color: theme.faint,
            fontFamily: theme.monoFont,
            fontSize: 10,
            formatter: (v: number) => formatY(v),
          },
          splitLine: { lineStyle: { color: theme.rule, type: "dashed", opacity: 0.7 } },
        },
        dataZoom,
        series: seriesList,
      };
    },
    [effectiveScale, formatX, formatY, logFloor, maxX, maxY, minX, minY, series, showSlider, xLabel, yLabel],
  );

  const handleCanvasClick = useCallback(
    (params: ECElementEvent) => {
      if (!onPointClick) return;
      const data = params.data as { value?: [number, number]; rawY?: number; pointLabel?: string; seriesId?: string } | undefined;
      if (!data || !Array.isArray(data.value)) return;
      onPointClick({
        seriesId: data.seriesId ?? params.seriesId ?? "",
        x: Number(data.value[0]),
        y: data.rawY ?? Number(data.value[1]),
        label: data.pointLabel,
      });
    },
    [onPointClick],
  );

  const handleExportPng = useCallback(() => {
    const url = chartRef.current?.exportPng(safeSlug(title, "line-chart"));
    if (url) {
      setExported(true);
      setTimeout(() => setExported(false), 1200);
    }
  }, [title]);

  if (xs.length === 0) return null;

  const logMin = Math.log10(logFloor);
  const logMax = Math.log10(Math.max(logFloor * 10, maxY));
  const sx = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW;
  const sy = (y: number) => {
    if (effectiveScale === "log") {
      const ly = Math.log10(Math.max(logFloor, y));
      const frac = logMax > logMin ? (ly - logMin) / (logMax - logMin) : 0.5;
      return padT + (1 - Math.max(0, Math.min(1, frac))) * plotH;
    }
    return padT + (1 - (y - minY) / (maxY - minY)) * plotH;
  };
  const yTicks =
    effectiveScale === "log"
      ? [logFloor, Math.pow(10, (logMin + logMax) * 0.5), Math.pow(10, logMax)]
      : [minY, (minY + maxY) * 0.5, maxY];
  const xTicks = xs.length <= 4 ? xs : [xs[0]!, xs[Math.floor(xs.length / 2)]!, xs[xs.length - 1]!];
  const activeX = hoverIdx !== null && xs[hoverIdx] !== undefined ? xs[hoverIdx]! : null;

  const svgFallback = (
    <>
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
              onClick={() => {
                if (!onPointClick) return;
                for (const s of series) {
                  const pt = s.points.find((p) => p.x === x);
                  if (pt) {
                    onPointClick({ seriesId: s.id, x: pt.x, y: pt.y, label: pt.label });
                    break;
                  }
                }
              }}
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
    </>
  );

  return (
    <figure className="mchart" data-scale={effectiveScale} aria-label={title ?? "Metric line chart"}>
      <div className="mchart-head">
        {title ? <span className="mchart-title">{title}</span> : <span className="mchart-title" />}
        <div className="mchart-head-right">
          {series.length > 0 ? (
            <span className="mchart-legend">
              {series.map((s) => (
                <span key={s.id} className={`mchart-leg-item tone-${s.tone}`}>
                  <span className="mchart-dot" aria-hidden="true" />
                  {s.label}
                </span>
              ))}
            </span>
          ) : null}
          <span className="mchart-actions">
            <button
              type="button"
              className="echart-btn"
              aria-pressed={effectiveScale === "log"}
              aria-label="Toggle logarithmic Y scale"
              disabled={!hasPositiveY}
              title={hasPositiveY ? "Switch between linear and logarithmic Y scale" : "Log scale requires positive values"}
              onClick={() => setYScale((prev) => (prev === "linear" ? "log" : "linear"))}
            >
              {effectiveScale === "log" ? "Log Y" : "Lin Y"}
            </button>
            {canvasActive ? (
              <>
                <button
                  type="button"
                  className="echart-btn"
                  title="Reset zoom and pan"
                  onClick={() => chartRef.current?.resetZoom()}
                >
                  Reset
                </button>
                <button
                  type="button"
                  className="echart-btn"
                  title="Export 2x PNG snapshot"
                  onClick={handleExportPng}
                >
                  {exported ? "Saved" : "PNG"}
                </button>
              </>
            ) : null}
          </span>
        </div>
      </div>

      <EChartCanvas
        buildOption={buildOption}
        height={showSlider ? Math.max(height, 184) : height}
        ariaLabel={title ?? "Line chart"}
        fallback={svgFallback}
        onPointClick={onPointClick ? handleCanvasClick : undefined}
        chartRef={chartRef}
        exportName={safeSlug(title, "line-chart")}
      />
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
  onBarClick,
}: {
  title?: string;
  items: BarDatum[];
  unit?: string;
  lowerIsBetter?: boolean;
  formatValue?: (v: number) => string;
  onBarClick?: (item: BarDatum) => void;
}) {
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [exported, setExported] = useState(false);
  const chartRef = useRef<EChartCanvasHandle | null>(null);
  const canvasActive = useMemo(() => canUseCanvas(), []);

  const maxVal = useMemo(() => Math.max(1e-9, ...items.map((it) => it.value)), [items]);
  const bestVal = useMemo(
    () => (items.length ? (lowerIsBetter ? Math.min(...items.map((i) => i.value)) : Math.max(...items.map((i) => i.value))) : 0),
    [items, lowerIsBetter],
  );

  const buildOption = useCallback(
    (theme: ChartTheme): EChartsCoreOption => {
      const labels = items.map((it) => (it.label.length > 32 ? `${it.label.slice(0, 31)}…` : it.label));
      const data = items.map((it) => {
        const isBest = Math.abs(it.value - bestVal) < 1e-9;
        const color = toneColor(theme, it.tone);
        return {
          value: it.value,
          datumId: it.id,
          fullLabel: it.label,
          sublabel: it.sublabel,
          isBest,
          itemStyle: {
            color,
            opacity: isBest ? 1 : 0.78,
            borderRadius: [0, 3, 3, 0],
            borderColor: isBest ? theme.focus : "transparent",
            borderWidth: isBest ? 1 : 0,
          },
        };
      });

      const showZoom = items.length >= 12;
      return {
        animation: false,
        backgroundColor: "transparent",
        textStyle: { color: theme.text, fontFamily: theme.monoFont, fontSize: 10 },
        grid: {
          left: 168,
          right: 78,
          top: 8,
          bottom: 10,
          containLabel: false,
        },
        tooltip: {
          trigger: "axis",
          axisPointer: { type: "shadow" },
          renderMode: "richText",
          confine: true,
          backgroundColor: theme.raised,
          borderColor: theme.rule,
          borderWidth: 1,
          textStyle: { color: theme.text, fontFamily: theme.monoFont, fontSize: 11 },
          formatter: (params: unknown) => {
            const first = (Array.isArray(params) ? params[0] : params) as {
              value?: number;
              data?: { fullLabel?: string; sublabel?: string; isBest?: boolean };
            } | undefined;
            if (!first) return "";
            const lines = [first.data?.fullLabel ?? ""];
            if (first.data?.sublabel) lines.push(first.data.sublabel);
            lines.push(`${formatValue(Number(first.value ?? 0))}${unit}${first.data?.isBest ? " ★ best" : ""}`);
            return lines.join("\n");
          },
        },
        xAxis: {
          type: "value",
          min: 0,
          max: maxVal * 1.04,
          show: false,
        },
        yAxis: {
          type: "category",
          inverse: true,
          data: labels,
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: { color: theme.text, fontFamily: theme.monoFont, fontSize: 10 },
        },
        dataZoom: showZoom ? [{ type: "inside", yAxisIndex: 0 }] : undefined,
        series: [
          {
            type: "bar",
            barMaxWidth: 14,
            showBackground: true,
            backgroundStyle: { color: theme.rule, opacity: 0.35, borderRadius: [0, 3, 3, 0] },
            label: {
              show: true,
              position: "right",
              color: theme.muted,
              fontFamily: theme.monoFont,
              fontSize: 10,
              formatter: (p: { value?: unknown }) => `${formatValue(Number(p.value ?? 0))}${unit}`,
            },
            data,
          },
        ],
      };
    },
    [bestVal, formatValue, items, maxVal, unit],
  );

  const handleBarClick = useCallback(
    (params: ECElementEvent) => {
      if (!onBarClick) return;
      const data = params.data as { datumId?: string } | undefined;
      const found = items.find((it) => it.id === data?.datumId);
      if (found) onBarClick(found);
    },
    [items, onBarClick],
  );

  const handleExportPng = useCallback(() => {
    const url = chartRef.current?.exportPng(safeSlug(title, "bar-chart"));
    if (url) {
      setExported(true);
      setTimeout(() => setExported(false), 1200);
    }
  }, [title]);

  if (items.length === 0) return null;

  const rowH = 22;
  const W = 520;
  const labelW = 190;
  const valW = 76;
  const barW = W - labelW - valW - 12;
  const H = items.length * rowH + 8;
  const canvasH = Math.max(88, Math.min(420, items.length * 26 + 20));

  const svgFallback = (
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
            onClick={() => onBarClick?.(it)}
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
  );

  return (
    <figure className="mchart" aria-label={title ?? "Comparison bar chart"}>
      {title || canvasActive ? (
        <div className="mchart-head">
          <span className="mchart-title">{title ?? ""}</span>
          <div className="mchart-head-right">
            <span className="faint mono">{lowerIsBetter ? "lower is better" : "higher is better"}</span>
            {canvasActive ? (
              <span className="mchart-actions">
                <button
                  type="button"
                  className="echart-btn"
                  title="Export 2x PNG snapshot"
                  onClick={handleExportPng}
                >
                  {exported ? "Saved" : "PNG"}
                </button>
              </span>
            ) : null}
          </div>
        </div>
      ) : null}
      <EChartCanvas
        buildOption={buildOption}
        height={canvasH}
        ariaLabel={title ?? "Bar chart"}
        fallback={svgFallback}
        onPointClick={onBarClick ? handleBarClick : undefined}
        chartRef={chartRef}
        exportName={safeSlug(title, "bar-chart")}
      />
    </figure>
  );
}
