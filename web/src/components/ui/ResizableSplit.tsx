// Strict-CSP resizable & collapsible 2- or 3-pane dock container.
// Uses CSS custom properties (`--split-left`, `--split-right`) via `vars(...)` so zero
// non-custom inline styles are ever emitted. Widths and collapse states persist per `dockId`.

import { useCallback, useEffect, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent, ReactNode } from "react";
import { Maximize2, Minimize2, PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from "lucide-react";
import { vars } from "../../controls/vars";
import { useLayoutStore } from "../../store/layout";

export interface ResizableSplitProps {
  dockId: string;
  left?: ReactNode;
  center: ReactNode;
  right?: ReactNode;
  defaultLeft?: number;
  defaultRight?: number;
  minLeft?: number;
  maxLeft?: number;
  minRight?: number;
  maxRight?: number;
  leftLabel?: string;
  rightLabel?: string;
  className?: string;
  dataMode?: string;
}

export function ResizableSplit({
  dockId,
  left,
  center,
  right,
  defaultLeft = 312,
  defaultRight = 316,
  minLeft = 220,
  maxLeft = 520,
  minRight = 220,
  maxRight = 540,
  leftLabel = "Left panel",
  rightLabel = "Right panel",
  className = "",
  dataMode,
}: ResizableSplitProps) {
  const dock = useLayoutStore((s) => s.docks[dockId]);
  const setDock = useLayoutStore((s) => s.setDock);
  const resetDock = useLayoutStore((s) => s.resetDock);

  const rootRef = useRef<HTMLDivElement | null>(null);
  const [containerW, setContainerW] = useState(0);

  useEffect(() => {
    const el = rootRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width ?? el.clientWidth;
      if (w > 0) setContainerW(Math.round(w));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const isNarrow = containerW > 0 && containerW < 880;
  const isVeryNarrow = containerW > 0 && containerW < 640;

  const focusCenter = Boolean(dock?.focusCenter);
  const leftCollapsed = focusCenter || (dock?.leftCollapsed !== undefined ? dock.leftCollapsed : isVeryNarrow);
  const rightCollapsed = focusCenter || (dock?.rightCollapsed !== undefined ? dock.rightCollapsed : isNarrow);

  const rawLeft = Math.max(minLeft, Math.min(maxLeft, dock?.left ?? defaultLeft));
  const rawRight = Math.max(minRight, Math.min(maxRight, dock?.right ?? defaultRight));

  // Keep the center stage usable on nonstandard / split-screen window sizes
  const bothOpen = Boolean(left) && !leftCollapsed && Boolean(right) && !rightCollapsed;
  const minCenter = 240;
  const maxBoth = Math.max(120, Math.floor((containerW - minCenter) / 2));
  const maxSingle = Math.max(140, Math.floor(containerW * 0.42));
  const leftCap = containerW > 0 ? Math.min(maxLeft, bothOpen ? maxBoth : maxSingle) : maxLeft;
  const rightCap = containerW > 0 ? Math.min(maxRight, bothOpen ? maxBoth : maxSingle) : maxRight;
  const leftPx = Math.min(rawLeft, leftCap);
  const rightPx = Math.min(rawRight, rightCap);

  const dragRef = useRef<{ side: "left" | "right"; startX: number; startW: number } | null>(null);

  const onPointerDown = useCallback(
    (side: "left" | "right") => (e: ReactPointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      const target = e.currentTarget;
      target.setPointerCapture?.(e.pointerId);
      dragRef.current = {
        side,
        startX: e.clientX,
        startW: side === "left" ? leftPx : rightPx,
      };
    },
    [leftPx, rightPx],
  );

  const onPointerMove = useCallback(
    (e: ReactPointerEvent<HTMLDivElement>) => {
      const drag = dragRef.current;
      if (!drag) return;
      const dx = e.clientX - drag.startX;
      if (drag.side === "left") {
        const next = Math.max(minLeft, Math.min(maxLeft, Math.round(drag.startW + dx)));
        setDock(dockId, { left: next, leftCollapsed: false, focusCenter: false });
      } else {
        const next = Math.max(minRight, Math.min(maxRight, Math.round(drag.startW - dx)));
        setDock(dockId, { right: next, rightCollapsed: false, focusCenter: false });
      }
    },
    [dockId, maxLeft, maxRight, minLeft, minRight, setDock],
  );

  const onPointerUp = useCallback((e: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return;
    e.currentTarget.releasePointerCapture?.(e.pointerId);
    dragRef.current = null;
  }, []);

  const onSashKey = useCallback(
    (side: "left" | "right") => (e: ReactKeyboardEvent<HTMLDivElement>) => {
      const step = e.shiftKey ? 40 : 16;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        if (side === "left") {
          setDock(dockId, { left: Math.max(minLeft, Math.min(maxLeft, leftPx + dir * step)) });
        } else {
          setDock(dockId, { right: Math.max(minRight, Math.min(maxRight, rightPx - dir * step)) });
        }
      } else if (e.key === "Home") {
        e.preventDefault();
        resetDock(dockId);
      }
    },
    [dockId, leftPx, maxLeft, maxRight, minLeft, minRight, resetDock, rightPx, setDock],
  );

  const hasLeft = Boolean(left);
  const hasRight = Boolean(right);

  return (
    <div
      ref={rootRef}
      className={`rsplit ${hasLeft ? "has-left" : ""} ${hasRight ? "has-right" : ""} ${leftCollapsed ? "left-collapsed" : ""} ${rightCollapsed ? "right-collapsed" : ""} ${className}`.trim()}
      data-mode={dataMode}
      data-narrow={isVeryNarrow ? "true" : undefined}
      style={vars({
        "--split-left": hasLeft && !leftCollapsed ? `${leftPx}px` : "0px",
        "--split-right": hasRight && !rightCollapsed ? `${rightPx}px` : "0px",
      })}
    >
      {hasLeft && !leftCollapsed ? <div className="rsplit-pane rsplit-left">{left}</div> : null}

      {hasLeft && !leftCollapsed ? (
        <div
          className="rsplit-sash"
          role="separator"
          aria-orientation="vertical"
          aria-label={`Resize ${leftLabel}`}
          aria-valuenow={leftPx}
          aria-valuemin={minLeft}
          aria-valuemax={maxLeft}
          tabIndex={0}
          title="Drag to resize · Double-click to reset"
          onPointerDown={onPointerDown("left")}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onDoubleClick={() => setDock(dockId, { left: defaultLeft })}
          onKeyDown={onSashKey("left")}
        />
      ) : null}

      <div className="rsplit-center">
        <div className="rsplit-controls" role="toolbar" aria-label="Panel layout">
          {hasLeft ? (
            <button
              type="button"
              className="rsplit-toggle"
              title={leftCollapsed ? `Show ${leftLabel}` : `Hide ${leftLabel}`}
              aria-label={leftCollapsed ? `Show ${leftLabel}` : `Hide ${leftLabel}`}
              onClick={() => setDock(dockId, { leftCollapsed: !leftCollapsed, focusCenter: false })}
            >
              {leftCollapsed ? <PanelLeftOpen size={13} /> : <PanelLeftClose size={13} />}
            </button>
          ) : null}
          {hasLeft && hasRight ? (
            <button
              type="button"
              className={`rsplit-toggle ${focusCenter ? "active" : ""}`}
              title={focusCenter ? "Restore side docks" : "Focus center stage"}
              aria-label={focusCenter ? "Restore side docks" : "Focus center stage"}
              onClick={() => setDock(dockId, { focusCenter: !focusCenter, leftCollapsed: false, rightCollapsed: false })}
            >
              {focusCenter ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
            </button>
          ) : null}
          {hasRight ? (
            <button
              type="button"
              className="rsplit-toggle"
              title={rightCollapsed ? `Show ${rightLabel}` : `Hide ${rightLabel}`}
              aria-label={rightCollapsed ? `Show ${rightLabel}` : `Hide ${rightLabel}`}
              onClick={() => setDock(dockId, { rightCollapsed: !rightCollapsed, focusCenter: false })}
            >
              {rightCollapsed ? <PanelRightOpen size={13} /> : <PanelRightClose size={13} />}
            </button>
          ) : null}
        </div>
        {center}
      </div>

      {hasRight && !rightCollapsed ? (
        <div
          className="rsplit-sash"
          role="separator"
          aria-orientation="vertical"
          aria-label={`Resize ${rightLabel}`}
          aria-valuenow={rightPx}
          aria-valuemin={minRight}
          aria-valuemax={maxRight}
          tabIndex={0}
          title="Drag to resize · Double-click to reset"
          onPointerDown={onPointerDown("right")}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onDoubleClick={() => setDock(dockId, { right: defaultRight })}
          onKeyDown={onSashKey("right")}
        />
      ) : null}

      {hasRight && !rightCollapsed ? <div className="rsplit-pane rsplit-right">{right}</div> : null}
    </div>
  );
}
