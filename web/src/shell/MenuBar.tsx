// The menu bar: the lamp, the wordmark, the seven menus (the fourth is named after the
// view), then Run and its live readout. Below 700 px the names fold into one button.

import { LayoutDashboard, Search } from "lucide-react";
import { closeFloats } from "../actions/effects";
import { useLayoutStore } from "../store/layout";
import { ui, useStore } from "../store/store";
import { viewDef } from "../store/tables";
import { openMenu, openMenuList } from "./menus";
import type { Sources } from "./readout";
import { RunButton } from "./RunButton";
import { activeWebTabOf } from "./viewRegistry";

export function MenuBar({ sources }: { sources: Sources }) {
  const menu = useStore(ui, (u) => u.menu);
  const webTab = useStore(ui, activeWebTabOf);
  const setMode = useLayoutStore((s) => s.setMode);
  const openCommand = useLayoutStore((s) => s.openCommand);
  const def = viewDef(sources.describe, sources.view);
  const open = menu && menu.list.kind !== "fold" ? menu.index : -1;
  const running = sources.shell.running;
  return (
    <header className="menubar" role="menubar" aria-label="Menus">
      <span className="lamp" data-on={String(running)} role="img" aria-label={running ? "running" : "idle"} />
      <span className="wordmark">TACHIBANA</span>
      <div className="menus">
        {def.menus.map((name, i) => (
          <button
            key={name}
            type="button"
            className="menu-name"
            role="menuitem"
            tabIndex={-1}
            data-menu={i}
            aria-haspopup="true"
            aria-expanded={open === i}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => (open === i ? closeFloats() : openMenu(i))}
            onMouseEnter={() => {
              if (menu && open !== i && menu.list.kind === "menu") openMenu(i);
            }}
          >
            {name}
          </button>
        ))}
      </div>
      <button type="button" className="menu-name menu-fold" data-menu="fold" aria-haspopup="true" aria-expanded={menu?.list.kind === "fold"} onMouseDown={(e) => e.preventDefault()} onClick={() => (menu ? closeFloats() : openMenuList())}>
        Menu ▾
      </button>
      <RunButton sources={sources} />
      <span className="readout">{webTab ? "" : sources.shell.readout}</span>
      <span className="bar-util-group">
        <button type="button" className="bar-util" aria-label="Command palette" onClick={() => openCommand("")}>
          <Search size={12} aria-hidden="true" />
          <span>⌘K</span>
        </button>
        <button type="button" className="bar-util" title="Studio layout" onClick={() => setMode("studio")}>
          <LayoutDashboard size={12} aria-hidden="true" />
          <span>Studio</span>
        </button>
      </span>
    </header>
  );
}
