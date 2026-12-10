// The menu bar: the lamp, the wordmark, the seven menus (the fourth is named after the
// view), then Run and its live readout. Below 700 px the names fold into one button.

import { closeFloats } from "../actions/effects";
import { ui, useStore } from "../store/store";
import { viewDef } from "../store/tables";
import { openMenu, openMenuList } from "./menus";
import type { Sources } from "./readout";
import { RunButton } from "./RunButton";

export function MenuBar({ sources }: { sources: Sources }) {
  const menu = useStore(ui, (u) => u.menu);
  const def = viewDef(sources.describe, sources.view);
  const open = menu && menu.list.kind !== "fold" ? menu.index : -1;
  const running = sources.shell.running;
  return (
    <header className="menubar" role="menubar" aria-label="Menus">
      <span className="lamp" data-on={String(running)} role="img" aria-label={running ? "running" : "idle"} />
      <span className="wordmark">NAVI</span>
      <span className="wordmark-sub">{sources.describe.about.name}</span>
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
      <span className="readout">{sources.shell.readout}</span>
    </header>
  );
}
