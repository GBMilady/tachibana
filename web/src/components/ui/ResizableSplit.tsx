// Strict-CSP resizable & collapsible 2- or 3-pane dock container.
// Uses `react-resizable-panels` (`Group`, `Panel`, `Separator`) on desktop viewports when
// `ResizeObserver` is available, with persisted pixel widths per `dockId`, responsive mobile
// overlay drawers (`data-narrow="true"` below 640px), and a zero-dependency fallback when
// `ResizeObserver` is unavailable (e.g. minimal jsdom environments).

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent, ReactNode } from "react";
import { Maximize2, Minimize2, PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from "lucide-react";
import { Group, Panel, Separator } from "react-resizable-panels";
import type { Layout, LayoutChangedMeta, PanelImperativeHandle } from "react-resizable-panels";
import { vars } from "../../controls/vars";
import { useLayoutStore } from "../../store/layout";

export interface ResizableSplitProps {
  dockId: string;
  id?: string;
  left?: ReactNode;
  center?: ReactNode;
  children?: ReactNode;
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
  /** The least width the center is given while the side panels keep their default sizes. */
  minCenter?: number;
  /** For a center that needs its room: where both panels and `minCenter` do not fit, one panel
      is open at a time, and the owner says which. (Not kept: with room for both, what the user
      last did with each panel holds.) */
  solo?: {
    /** null: the left one, or none in a window too narrow to dock it. */
    open: "left" | "right" | "none" | null;
    onOpen: (side: "left" | "right" | "none") => void;
  };
}

/** What a center can always be dragged down to. */
const HARD_CENTER = 240;

export function ResizableSplit({
  dockId,
  id,
  left,
  center,
  children,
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
  minCenter = HARD_CENTER,
  solo,
}: ResizableSplitProps) {
  const dock = useLayoutStore((s) => s.docks[dockId]);
  const setDock = useLayoutStore((s) => s.setDock);
  const resetDock = useLayoutStore((s) => s.resetDock);

  const rootRef = useRef<HTMLDivElement | null>(null);
  const leftPanelRef = useRef<PanelImperativeHandle | null>(null);
  const rightPanelRef = useRef<PanelImperativeHandle | null>(null);
  const [containerW, setContainerW] = useState(0);

  const hasResizeObserver = typeof window !== "undefined" && typeof window.ResizeObserver === "function";

  useLayoutEffect(() => {
    const el = rootRef.current;
    if (!el || !hasResizeObserver) return;
    // (measured before the first paint: which panels are open depends on it)
    if (el.clientWidth > 0) setContainerW(el.clientWidth);
    const ro = new window.ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width ?? el.clientWidth;
      if (w > 0) setContainerW(Math.round(w));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [hasResizeObserver]);

  const isNarrow = containerW > 0 && containerW < 880;
  const isVeryNarrow = containerW > 0 && containerW < 640;

  const focusCenter = Boolean(dock?.focusCenter);
  const crowded = solo !== undefined && containerW > 0 && containerW < minLeft + minRight + minCenter;
  const soloOpen = solo?.open ?? (isVeryNarrow ? "none" : "left");
  const leftCollapsed = focusCenter || (crowded ? soloOpen !== "left" : (dock?.leftCollapsed ?? isVeryNarrow));
  const rightCollapsed = focusCenter || (crowded ? soloOpen !== "right" : (dock?.rightCollapsed ?? isNarrow));

  const rawLeft = Math.max(minLeft, Math.min(maxLeft, dock?.left ?? defaultLeft));
  const rawRight = Math.max(minRight, Math.min(maxRight, dock?.right ?? defaultRight));

  // Keep the center stage usable on nonstandard / split-screen window sizes
  const hasLeft = Boolean(left);
  const hasRight = Boolean(right);
  const showLeft = hasLeft && !leftCollapsed;
  const showRight = hasRight && !rightCollapsed;
  const bothOpen = showLeft && showRight;
  const maxBoth = Math.max(120, Math.floor((containerW - HARD_CENTER) / 2));
  const maxSingle = Math.max(140, Math.floor(containerW * 0.42));
  const leftCap = containerW > 0 ? Math.min(maxLeft, bothOpen ? maxBoth : maxSingle) : maxLeft;
  const rightCap = containerW > 0 ? Math.min(maxRight, bothOpen ? maxBoth : maxSingle) : maxRight;
  const leftMin = Math.min(minLeft, leftCap);
  const rightMin = Math.min(minRight, rightCap);
  // a panel the user has not sized gives way to `minCenter`, down to its own least width
  const spare = minCenter > HARD_CENTER && containerW > 0 ? containerW - minCenter : Infinity;
  const giveWay = (px: number, min: number, own: number | undefined, other: number) =>
    own === undefined ? Math.max(min, Math.min(px, spare - other)) : px;
  const leftPx = giveWay(Math.min(rawLeft, leftCap), leftMin, dock?.left, showRight ? rightMin : 0);
  const rightPx = giveWay(Math.min(rawRight, rightCap), rightMin, dock?.right, showLeft ? leftPx : 0);

  // (a mounted panel keeps its pixels as the window changes: an unsized one is told its new
  // width, a frame later, since the group knows nothing of a panel in the commit that mounts it)
  const leftAuto = showLeft && dock?.left === undefined && spare !== Infinity;
  const rightAuto = showRight && dock?.right === undefined && spare !== Infinity;
  useEffect(() => {
    if (!leftAuto && !rightAuto) return;
    const raf = requestAnimationFrame(() => {
      if (leftAuto) leftPanelRef.current?.resize(leftPx);
      if (rightAuto) rightPanelRef.current?.resize(rightPx);
    });
    return () => cancelAnimationFrame(raf);
  }, [leftAuto, leftPx, rightAuto, rightPx]);

  const toggle = (side: "left" | "right") => {
    const open = side === "left" ? !leftCollapsed : !rightCollapsed;
    if (crowded) {
      if (focusCenter) setDock(dockId, { focusCenter: false });
      solo.onOpen(open ? "none" : side);
    } else setDock(dockId, side === "left" ? { leftCollapsed: open, focusCenter: false } : { rightCollapsed: open, focusCenter: false });
  };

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

  const handleGroupLayoutChanged = useCallback(
    (_layout: Layout, meta: LayoutChangedMeta) => {
      if (!meta.isUserInteraction) return;
      const nextPatch: { left?: number; right?: number } = {};
      if (showLeft && leftPanelRef.current) {
        const px = Math.round(leftPanelRef.current.getSize().inPixels);
        if (px > 0) nextPatch.left = Math.max(minLeft, Math.min(maxLeft, px));
      }
      if (showRight && rightPanelRef.current) {
        const px = Math.round(rightPanelRef.current.getSize().inPixels);
        if (px > 0) nextPatch.right = Math.max(minRight, Math.min(maxRight, px));
      }
      if (nextPatch.left !== undefined || nextPatch.right !== undefined) {
        setDock(dockId, nextPatch);
      }
    },
    [dockId, maxLeft, maxRight, minLeft, minRight, setDock, showLeft, showRight],
  );

  const resetLeftSize = useCallback(() => {
    setDock(dockId, { left: defaultLeft });
    leftPanelRef.current?.resize(defaultLeft);
  }, [defaultLeft, dockId, setDock]);

  const resetRightSize = useCallback(() => {
    setDock(dockId, { right: defaultRight });
    rightPanelRef.current?.resize(defaultRight);
  }, [defaultRight, dockId, setDock]);

  const usePanelsEngine = hasResizeObserver && !isVeryNarrow;
  const stageContent = center ?? children;

  const centerStage = (
    <div className="rsplit-center">
      <div className="rsplit-controls" role="toolbar" aria-label="Panel layout">
        {hasLeft ? (
          <button
            type="button"
            className="rsplit-toggle"
            title={leftCollapsed ? `Show ${leftLabel}` : `Hide ${leftLabel}`}
            aria-label={leftCollapsed ? `Show ${leftLabel}` : `Hide ${leftLabel}`}
            onClick={() => toggle("left")}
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
            onClick={() => setDock(dockId, crowded ? { focusCenter: !focusCenter } : { focusCenter: !focusCenter, leftCollapsed: false, rightCollapsed: false })}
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
            onClick={() => toggle("right")}
          >
            {rightCollapsed ? <PanelRightOpen size={13} /> : <PanelRightClose size={13} />}
          </button>
        ) : null}
      </div>
      {stageContent}
    </div>
  );

  return (
    <div
      ref={rootRef}
      id={id}
      className={`rsplit ${hasLeft ? "has-left" : ""} ${hasRight ? "has-right" : ""} ${leftCollapsed ? "left-collapsed" : ""} ${rightCollapsed ? "right-collapsed" : ""} ${className}`.trim()}
      data-mode={dataMode}
      data-narrow={isVeryNarrow ? "true" : undefined}
      data-engine={usePanelsEngine ? "panels" : "fallback"}
      style={vars({
        "--split-left": showLeft ? `${leftPx}px` : "0px",
        "--split-right": showRight ? `${rightPx}px` : "0px",
      })}
    >
      {usePanelsEngine ? (
        <Group
          id={`rsplit-${dockId}`}
          orientation="horizontal"
          className="rsplit-group"
          onLayoutChanged={handleGroupLayoutChanged}
        >
          {showLeft ? (
            <Panel
              key="left"
              id="left"
              panelRef={leftPanelRef}
              className="rsplit-panel rsplit-panel-left"
              defaultSize={leftPx}
              minSize={leftMin}
              maxSize={leftCap}
              groupResizeBehavior="preserve-pixel-size"
            >
              <div className="rsplit-pane rsplit-left">{left}</div>
            </Panel>
          ) : null}

          {showLeft ? (
            <Separator
              key="sash-left"
              id="sash-left"
              className="rsplit-sash"
              aria-label={`Resize ${leftLabel}`}
              title="Drag to resize · Double-click to reset"
              onDoubleClick={resetLeftSize}
            />
          ) : null}

          <Panel
            key="center"
            id="center"
            className="rsplit-panel rsplit-panel-center"
            minSize={HARD_CENTER}
            groupResizeBehavior="preserve-relative-size"
          >
            {centerStage}
          </Panel>

          {showRight ? (
            <Separator
              key="sash-right"
              id="sash-right"
              className="rsplit-sash"
              aria-label={`Resize ${rightLabel}`}
              title="Drag to resize · Double-click to reset"
              onDoubleClick={resetRightSize}
            />
          ) : null}

          {showRight ? (
            <Panel
              key="right"
              id="right"
              panelRef={rightPanelRef}
              className="rsplit-panel rsplit-panel-right"
              defaultSize={rightPx}
              minSize={rightMin}
              maxSize={rightCap}
              groupResizeBehavior="preserve-pixel-size"
            >
              <div className="rsplit-pane rsplit-right">{right}</div>
            </Panel>
          ) : null}
        </Group>
      ) : (
        <>
          {showLeft ? <div className="rsplit-pane rsplit-left">{left}</div> : null}

          {showLeft ? (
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

          {centerStage}

          {showRight ? (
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

          {showRight ? <div className="rsplit-pane rsplit-right">{right}</div> : null}
        </>
      )}
    </div>
  );
}
