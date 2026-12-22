// An open menu: entries with their value now and their keys, rules between groups, the
// highlighted entry filled, and a foot that says what the highlighted entry does or why it
// is unavailable here. It hangs under its name in the bar, viewport-clamped on both axes.

import { Fragment, useLayoutEffect, useRef, useState } from "react";
import { isShown } from "../actions/focus";
import { px, vars } from "../controls/vars";
import { ui, useStore } from "../store/store";
import { viewDef } from "../store/tables";
import { choose, entriesOf, setActive } from "./menus";
import type { Sources } from "./readout";

export function Menu({ sources }: { sources: Sources }) {
  const menu = useStore(ui, (u) => u.menu);
  const ref = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState({ x: 8, y: 32, room: 0 });
  const entries = menu ? entriesOf(menu, sources) : [];
  const index = menu?.index ?? -1;
  const kind = menu?.list.kind ?? "";
  const count = entries.length;

  useLayoutEffect(() => {
    if (index < 0) return;
    const lay = () => {
      const named = document.querySelector<HTMLElement>(`.menus [data-menu="${index}"]`);
      // (the bar's own name, else whichever button folds the menus: Classic's below 1020 px, Studio's)
      const anchor = isShown(named) ? named : document.querySelector<HTMLElement>('[data-menu="fold"]');
      const box = anchor?.getBoundingClientRect();
      if (!box || !ref.current) return;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const menuW = ref.current.offsetWidth || 340;
      const maxX = Math.max(8, vw - menuW - 8);
      const x = Math.max(8, Math.min(box.left, maxX));
      const y = Math.max(8, Math.min(box.bottom, Math.max(8, vh - 128)));
      const room = Math.max(120, vh - y - 8);
      setPlace({ x, y, room });
    };
    lay();
    window.addEventListener("resize", lay);
    return () => window.removeEventListener("resize", lay);
  }, [index, kind, count]);

  useLayoutEffect(() => {
    // the highlighted entry stays in sight in a list longer than the window
    ref.current?.querySelector('[data-active="true"]')?.scrollIntoView?.({ block: "nearest" });
  }, [menu?.active]);

  if (!menu) return null;
  const name = viewDef(sources.describe, sources.view).menus[menu.index] ?? "Menu";
  const activeEntry = entries[menu.active];
  const activeId = activeEntry ? `menu-entry-${menu.index}-${menu.active}` : undefined;
  return (
    <div
      ref={ref}
      className="menu float"
      role="menu"
      aria-label={name}
      aria-orientation="vertical"
      aria-activedescendant={activeId}
      style={vars({ "--x": px(place.x), "--y": px(place.y), "--max-h": px(place.room) })}
    >
      {entries.map((e, i) => (
        <Fragment key={e.id}>
          {e.sep && i > 0 ? <div className="menu-sep" role="separator" /> : null}
          <button
            id={`menu-entry-${menu.index}-${i}`}
            type="button"
            className="menu-entry"
            role={e.checked === undefined ? "menuitem" : "menuitemradio"}
            tabIndex={-1}
            aria-disabled={e.disabled ? true : undefined}
            aria-checked={e.checked}
            data-active={String(i === menu.active)}
            onMouseEnter={() => setActive(i, entries)}
            onFocus={() => setActive(i, entries)}
            onClick={() => choose(i, 1, entries)}
            onContextMenu={(ev) => {
              ev.preventDefault();
              choose(i, -1, entries);
            }}
          >
            <span className="label">{e.label}</span>
            <span className="value">{e.value}</span>
            <span className="keys">{e.keys}</span>
          </button>
        </Fragment>
      ))}
      <div className="menu-foot">{activeEntry?.foot ?? ""}</div>
    </div>
  );
}
