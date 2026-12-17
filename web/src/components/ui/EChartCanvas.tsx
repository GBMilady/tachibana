// Lazy-loaded, tree-shaken ECharts 6 Canvas renderer.
// Dynamically imports only `echarts/core` + required charts/components/CanvasRenderer so
// `echarts` and `zrender` remain cleanly isolated in Vite's lazy `echarts` chunk.
// Dynamically tracks `document.documentElement[data-theme]` mutations and container resizes,
// exports crisp 2x PNG snapshots, and degrades cleanly to a caller-supplied fallback in jsdom.

import { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import type { ReactNode, Ref } from "react";
import type * as EChartsCore from "echarts/core";
import type { ECElementEvent, ECharts, EChartsCoreOption } from "echarts/core";
import { px, vars } from "../../controls/vars";
import "../../styles/views-charts.css";

export interface ChartTheme {
  surface: string;
  raised: string;
  sel: string;
  rule: string;
  text: string;
  muted: string;
  faint: string;
  accent: string;
  focus: string;
  busy: string;
  good: string;
  warn: string;
  error: string;
  fp32: string;
  n64: string;
  dense: string;
  moe: string;
  bar: string;
  onprimary: string;
  heat0: string;
  heat1: string;
  heat2: string;
  heat3: string;
  heat4: string;
  uiFont: string;
  monoFont: string;
  roleColor: (role: string) => string;
}

export interface EChartCanvasHandle {
  resetZoom: () => void;
  exportPng: (filename?: string) => string | null;
  resize: () => void;
  getInstance: () => ECharts | null;
}

export interface EChartCanvasProps {
  /** Theme-aware option builder (preferred; re-runs automatically when data-theme changes). */
  buildOption?: (theme: ChartTheme) => EChartsCoreOption;
  /** Static option when theme colors do not need dynamic recomputation. */
  option?: EChartsCoreOption;
  /** CSS pixel height of the canvas container (passed via `--echart-h`). */
  height?: number;
  className?: string;
  ariaLabel?: string;
  /** Rendered cleanly when Canvas 2D is unavailable (e.g. jsdom) or while loading. */
  fallback?: ReactNode;
  onPointClick?: (params: ECElementEvent) => void;
  onPointDblClick?: (params: ECElementEvent) => void;
  chartRef?: Ref<EChartCanvasHandle>;
  /** Optional inline Reset Zoom / Export PNG toolbar above the canvas. */
  showToolbar?: boolean;
  exportName?: string;
}

type EChartsCoreModule = typeof EChartsCore;

let echartsLoader: Promise<EChartsCoreModule> | null = null;

function loadECharts(): Promise<EChartsCoreModule> {
  if (!echartsLoader) {
    echartsLoader = Promise.all([
      import("echarts/core"),
      import("echarts/charts"),
      import("echarts/components"),
      import("echarts/renderers"),
    ]).then(([core, charts, components, renderers]) => {
      core.use([
        charts.LineChart,
        charts.BarChart,
        charts.HeatmapChart,
        charts.ScatterChart,
        components.GridComponent,
        components.TooltipComponent,
        components.LegendComponent,
        components.DataZoomComponent,
        components.VisualMapComponent,
        renderers.CanvasRenderer,
      ]);
      return core;
    });
  }
  return echartsLoader;
}

/** Detect whether a real 2D Canvas context is available without triggering jsdom stderr noise. */
export function canUseCanvas(): boolean {
  if (typeof document === "undefined" || typeof HTMLCanvasElement === "undefined") {
    return false;
  }
  const protoGetContext = HTMLCanvasElement.prototype.getContext;
  if (typeof protoGetContext !== "function") {
    return false;
  }
  const isJsdom = typeof navigator !== "undefined" && /\bjsdom\b/i.test(navigator.userAgent);
  const isMocked = "mock" in protoGetContext;
  if (isJsdom && !isMocked) {
    return false;
  }
  try {
    const canvas = document.createElement("canvas");
    return canvas.getContext("2d") !== null;
  } catch {
    return false;
  }
}

/** Read active CSS role tokens from `document.documentElement` for Canvas rendering. */
export function readChartTheme(): ChartTheme {
  const computed = typeof document !== "undefined" && typeof getComputedStyle === "function"
    ? getComputedStyle(document.documentElement)
    : null;
  const pick = (names: string[], fallback: string): string => {
    if (computed) {
      for (const name of names) {
        const val = computed.getPropertyValue(name).trim();
        if (val) return val;
      }
    }
    return fallback;
  };

  const surface = pick(["--surface"], "#111317");
  const raised = pick(["--raised"], "#1a1d24");
  const sel = pick(["--sel"], "#252b36");
  const rule = pick(["--rule"], "#2e3542");
  const text = pick(["--text"], "#e6ebf2");
  const muted = pick(["--muted"], "#9aa4b2");
  const faint = pick(["--faint"], "#6c7686");
  const accent = pick(["--accent"], "#5ea8ff");
  const focus = pick(["--focus"], accent);
  const busy = pick(["--busy"], "#d6a44b");
  const good = pick(["--good"], "#46c47e");
  const warn = pick(["--warn"], "#e39b3d");
  const error = pick(["--error"], "#e25c5c");
  const fp32 = pick(["--fp32"], "#68b5ff");
  const n64 = pick(["--n64"], "#c58cff");
  const dense = pick(["--dense"], fp32);
  const moe = pick(["--moe"], n64);
  const bar = pick(["--bar"], accent);
  const onprimary = pick(["--onprimary"], surface);
  const heat0 = pick(["--heat-0", "--surface"], surface);
  const heat1 = pick(["--heat-1", "--heat1", "--raised"], raised);
  const heat2 = pick(["--heat-2", "--heat2", "--muted"], muted);
  const heat3 = pick(["--heat-3", "--heat3", "--accent"], accent);
  const heat4 = pick(["--heat-4", "--bar", "--accent"], bar);
  const uiFont = pick(["--ui"], "system-ui, sans-serif");
  const monoFont = pick(["--mono"], "ui-monospace, monospace");

  const table: Record<string, string> = {
    surface,
    raised,
    sel,
    rule,
    text,
    muted,
    faint,
    accent,
    focus,
    busy,
    good,
    warn,
    error,
    fp32,
    n64,
    dense,
    moe,
    bar,
    onprimary,
    heat1,
    heat2,
    heat3,
  };

  const roleColor = (role: string): string => {
    const clean = role.replace(/^--/, "");
    if (table[clean]) return table[clean]!;
    return pick([`--${clean}`], text);
  };

  return {
    surface,
    raised,
    sel,
    rule,
    text,
    muted,
    faint,
    accent,
    focus,
    busy,
    good,
    warn,
    error,
    fp32,
    n64,
    dense,
    moe,
    bar,
    onprimary,
    heat0,
    heat1,
    heat2,
    heat3,
    heat4,
    uiFont,
    monoFont,
    roleColor,
  };
}

function dataUrlToBlob(dataUrl: string): Blob | null {
  const comma = dataUrl.indexOf(",");
  if (comma < 0) return null;
  const header = dataUrl.slice(0, comma);
  const b64 = dataUrl.slice(comma + 1);
  const mimeMatch = /^data:([^;]+);base64$/i.exec(header);
  const mime = mimeMatch?.[1] ?? "image/png";
  if (typeof atob !== "function") return null;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new Blob([bytes], { type: mime });
}

function triggerPngDownload(dataUrl: string, filename: string): void {
  const safeName = filename.endsWith(".png") ? filename : `${filename}.png`;
  const blob = dataUrlToBlob(dataUrl);
  if (blob && typeof URL !== "undefined" && typeof URL.createObjectURL === "function" && typeof document !== "undefined") {
    const objectUrl = URL.createObjectURL(blob);
    const el = document.createElement("a");
    el.setAttribute("download", safeName);
    el.setAttribute("href", objectUrl);
    el.click();
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
    return;
  }
  if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    void navigator.clipboard.writeText(dataUrl);
  }
}

export function EChartCanvas({
  buildOption,
  option,
  height = 180,
  className,
  ariaLabel = "Interactive chart",
  fallback = null,
  onPointClick,
  onPointDblClick,
  chartRef,
  showToolbar = false,
  exportName = "tachibana-chart",
}: EChartCanvasProps) {
  const canvasSupported = useMemo(() => canUseCanvas(), []);
  const hostRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<ECharts | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const [themeTick, setThemeTick] = useState(0);
  const [exported, setExported] = useState(false);

  const clickRef = useRef(onPointClick);
  const dblClickRef = useRef(onPointDblClick);
  useEffect(() => {
    clickRef.current = onPointClick;
    dblClickRef.current = onPointDblClick;
  }, [onPointClick, onPointDblClick]);

  // Observe `document.documentElement[data-theme]` mutations for instant theme sync
  useEffect(() => {
    if (!canvasSupported || typeof MutationObserver === "undefined" || typeof document === "undefined") {
      return undefined;
    }
    const mo = new MutationObserver(() => {
      setThemeTick((t) => t + 1);
    });
    mo.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme", "class", "style"],
    });
    return () => mo.disconnect();
  }, [canvasSupported]);

  const theme = useMemo(() => {
    void themeTick;
    return readChartTheme();
  }, [themeTick]);

  const resolvedOption = useMemo<EChartsCoreOption | null>(() => {
    if (buildOption) return buildOption(theme);
    return option ?? null;
  }, [buildOption, option, theme]);

  // Lazily mount ECharts 6 Canvas instance and attach ResizeObserver + pointer handlers
  useEffect(() => {
    if (!canvasSupported || failed) return undefined;
    const node = hostRef.current;
    if (!node) return undefined;

    let disposed = false;
    let ro: ResizeObserver | null = null;

    loadECharts()
      .then((echarts) => {
        if (disposed || !hostRef.current) return;
        const chart = echarts.init(hostRef.current, undefined, { renderer: "canvas" });
        instanceRef.current = chart;

        chart.on("click", (params: ECElementEvent) => {
          clickRef.current?.(params);
        });
        chart.on("dblclick", (params: ECElementEvent) => {
          dblClickRef.current?.(params);
        });

        if (typeof ResizeObserver !== "undefined") {
          ro = new ResizeObserver(() => {
            if (!chart.isDisposed()) {
              chart.resize();
            }
          });
          ro.observe(hostRef.current);
        }

        setReady(true);
      })
      .catch(() => {
        if (!disposed) setFailed(true);
      });

    return () => {
      disposed = true;
      ro?.disconnect();
      if (instanceRef.current && !instanceRef.current.isDisposed()) {
        instanceRef.current.dispose();
      }
      instanceRef.current = null;
      setReady(false);
    };
  }, [canvasSupported, failed]);

  // Apply option updates (including theme switches) smoothly
  useEffect(() => {
    const chart = instanceRef.current;
    if (!ready || !chart || chart.isDisposed() || !resolvedOption) return;
    chart.setOption(resolvedOption, { notMerge: true, lazyUpdate: false });
  }, [ready, resolvedOption]);

  // Resize when explicit height prop changes
  useEffect(() => {
    const chart = instanceRef.current;
    if (!ready || !chart || chart.isDisposed()) return;
    chart.resize();
  }, [ready, height]);

  const handleResetZoom = useCallback(() => {
    const chart = instanceRef.current;
    if (!chart || chart.isDisposed()) return;
    chart.dispatchAction({ type: "dataZoom", start: 0, end: 100 });
    chart.dispatchAction({ type: "restore" });
  }, []);

  const handleExportPng = useCallback(
    (nameOverride?: string): string | null => {
      const chart = instanceRef.current;
      if (!chart || chart.isDisposed()) return null;
      const dataUrl = chart.getDataURL({
        type: "png",
        pixelRatio: 2,
        backgroundColor: theme.surface,
      });
      triggerPngDownload(dataUrl, nameOverride ?? exportName);
      setExported(true);
      setTimeout(() => setExported(false), 1200);
      return dataUrl;
    },
    [exportName, theme.surface],
  );

  useImperativeHandle(
    chartRef,
    () => ({
      resetZoom: handleResetZoom,
      exportPng: handleExportPng,
      resize: () => {
        const chart = instanceRef.current;
        if (chart && !chart.isDisposed()) chart.resize();
      },
      getInstance: () => instanceRef.current,
    }),
    [handleResetZoom, handleExportPng],
  );

  if (!canvasSupported || failed) {
    return <>{fallback}</>;
  }

  return (
    <div className={className ? `echart-shell ${className}` : "echart-shell"} data-renderer="echarts-canvas">
      {showToolbar ? (
        <div className="echart-toolbar">
          <button type="button" className="echart-btn" onClick={handleResetZoom} title="Reset zoom and pan">
            Reset
          </button>
          <button type="button" className="echart-btn" onClick={() => handleExportPng()} title="Export 2x PNG snapshot">
            {exported ? "Saved" : "PNG"}
          </button>
        </div>
      ) : null}
      <div
        ref={hostRef}
        className="echart-host"
        role="img"
        aria-label={ariaLabel}
        style={vars({ "--echart-h": px(height) })}
      />
      {!ready ? <div className="echart-loading">loading canvas…</div> : null}
    </div>
  );
}
