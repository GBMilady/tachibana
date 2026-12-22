// Subtle horizontal scroll-overflow affordance wrapper.
// Tracks scrollLeft / scrollWidth / clientWidth via ResizeObserver + scroll events and
// reveals soft edge fade masks + clickable chevron nudge buttons ONLY when content
// actually extends past the left or right edge. Zero inline styles, 100% strict-CSP safe.

import { useCallback, useEffect, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";

export interface ScrollCueProps {
  children: ReactNode;
  className?: string;
  trackClassName?: string;
  surface?: "surface" | "raised";
  role?: string;
  ariaLabel?: string;
  dataPane?: string;
  onKeyDown?: (e: ReactKeyboardEvent<HTMLDivElement>) => void;
  stepPx?: number;
  /** What is current in the track (a tab's id, a step). When it changes, the item marked
      selected or pressed is brought clear of the edges. */
  follow?: string | number;
}

/** Scrolls the track so that its selected or pressed item is clear of the chevrons and fades. */
function keepClear(el: HTMLElement) {
  const at = el.querySelector<HTMLElement>('[aria-selected="true"], [aria-pressed="true"]');
  if (!at) return;
  const box = el.getBoundingClientRect();
  const item = at.getBoundingClientRect();
  const edge = 32;
  if (item.left < box.left + edge) el.scrollLeft -= box.left + edge - item.left;
  else if (item.right > box.right - edge) el.scrollLeft += item.right - (box.right - edge);
}

export function ScrollCue({
  children,
  className = "",
  trackClassName = "",
  surface = "surface",
  role,
  ariaLabel,
  dataPane,
  onKeyDown,
  stepPx = 180,
  follow,
}: ScrollCueProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const sizeRef = useRef("");
  const follows = follow !== undefined;
  const [edges, setEdges] = useState({ left: false, right: false, overflow: false });

  const measure = useCallback(() => {
    const el = trackRef.current;
    if (!el) return;
    const maxScroll = Math.max(0, el.scrollWidth - el.clientWidth);
    const overflow = maxScroll > 2;
    const left = el.scrollLeft > 2;
    const right = maxScroll - el.scrollLeft > 2;
    setEdges((prev) =>
      prev.left === left && prev.right === right && prev.overflow === overflow
        ? prev
        : { left, right, overflow },
    );
  }, []);

  useEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    measure();
    const onScroll = () => measure();
    el.addEventListener("scroll", onScroll, { passive: true });
    let ro: ResizeObserver | undefined;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => {
        measure();
        const size = `${el.clientWidth}/${el.scrollWidth}`;
        if (follows && sizeRef.current !== "" && sizeRef.current !== size) keepClear(el);
        sizeRef.current = size;
      });
      ro.observe(el);
      Array.from(el.children).forEach((child) => ro?.observe(child));
    }
    const raf = typeof requestAnimationFrame !== "undefined" ? requestAnimationFrame(measure) : 0;
    return () => {
      el.removeEventListener("scroll", onScroll);
      ro?.disconnect();
      if (raf && typeof cancelAnimationFrame !== "undefined") cancelAnimationFrame(raf);
    };
  }, [measure, children, follows]);

  // (the track also narrows after the fact, as a readout beside it arrives: what is current is
  // brought back then, but not on a plain re-render, which would undo the user's own scroll)
  useEffect(() => {
    if (follow !== undefined && trackRef.current) keepClear(trackRef.current);
  }, [follow, edges.overflow]);

  const nudge = (dir: -1 | 1) => {
    const el = trackRef.current;
    if (!el) return;
    if (typeof el.scrollBy === "function") {
      el.scrollBy({ left: dir * stepPx, behavior: "smooth" });
    } else {
      el.scrollLeft += dir * stepPx;
    }
  };

  return (
    <div
      className={`scroll-cue-wrap ${className}`.trim()}
      data-surface={surface}
      data-overflow={edges.overflow ? "true" : undefined}
      data-can-left={String(edges.left)}
      data-can-right={String(edges.right)}
    >
      <div
        ref={trackRef}
        className={`scroll-cue-track ${trackClassName}`.trim()}
        role={role}
        aria-label={ariaLabel}
        data-pane={dataPane}
        onKeyDown={onKeyDown}
      >
        {children}
      </div>
      {edges.left ? (
        <button
          type="button"
          tabIndex={-1}
          className="scroll-cue-btn left"
          aria-label="Scroll left"
          title="Scroll left"
          onClick={() => nudge(-1)}
        >
          <ChevronLeft size={13} aria-hidden="true" />
        </button>
      ) : null}
      {edges.right ? (
        <button
          type="button"
          tabIndex={-1}
          className="scroll-cue-btn right"
          aria-label="Scroll right"
          title="Scroll right"
          onClick={() => nudge(1)}
        >
          <ChevronRight size={13} aria-hidden="true" />
        </button>
      ) : null}
    </div>
  );
}
