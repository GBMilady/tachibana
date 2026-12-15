// Radix UI accessible Theme Picker dropdown (`@radix-ui/react-dropdown-menu`)
// and Tooltip button helper (`@radix-ui/react-tooltip`), styled strictly with
// Tachibana's 18-theme CSS variables (`var(--*)` / `color-mix(...)`).

import type { ReactNode } from "react";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import * as Tooltip from "@radix-ui/react-tooltip";
import { Check, Palette } from "lucide-react";
import { call } from "../../bus/client";
import { OP, SETTING } from "../../gen/ids";
import { rowOf, settings } from "../../store/settings";
import { status, useStore } from "../../store/store";
import { tables } from "../../store/tables";

export function ThemeDropdown() {
  const describe = useStore(tables);
  const got = useStore(settings);
  const activeTheme = String(rowOf(got, SETTING.display_theme)?.value ?? "");
  const themes = describe?.themes.themes ?? [];
  const activeLabel = themes.find((t) => t.name === activeTheme)?.label ?? (activeTheme || "default");
  const darkThemes = themes.filter((t) => t.kind === "dark");
  const lightThemes = themes.filter((t) => t.kind === "light");

  const applyTheme = (name: string, label: string) => {
    void call(OP.settings_set, { values: { [SETTING.display_theme]: name }, scope: "session" });
    status(`Theme: ${label}`);
  };

  return (
    <DropdownMenu.Root modal={false}>
      <DropdownMenu.Trigger asChild>
        <button
          type="button"
          className="studio-icon-btn"
          aria-label="Switch theme"
          title={`Theme: ${activeLabel}`}
        >
          <Palette size={14} aria-hidden="true" />
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content className="rx-menu" sideOffset={6} align="end">
          <DropdownMenu.Label className="rx-menu-label">Dark Themes ({darkThemes.length})</DropdownMenu.Label>
          {darkThemes.map((t) => (
            <DropdownMenu.Item
              key={t.name}
              className={`rx-menu-item${t.name === activeTheme ? " active" : ""}`}
              onSelect={() => applyTheme(t.name, t.label)}
            >
              <span className="rx-menu-name">{t.label}</span>
              <span className="rx-menu-check" aria-hidden="true">
                {t.name === activeTheme ? <Check size={12} /> : null}
              </span>
            </DropdownMenu.Item>
          ))}
          {lightThemes.length > 0 ? (
            <>
              <DropdownMenu.Separator className="rx-menu-sep" />
              <DropdownMenu.Label className="rx-menu-label">Light Themes ({lightThemes.length})</DropdownMenu.Label>
              {lightThemes.map((t) => (
                <DropdownMenu.Item
                  key={t.name}
                  className={`rx-menu-item${t.name === activeTheme ? " active" : ""}`}
                  onSelect={() => applyTheme(t.name, t.label)}
                >
                  <span className="rx-menu-name">{t.label}</span>
                  <span className="rx-menu-check" aria-hidden="true">
                    {t.name === activeTheme ? <Check size={12} /> : null}
                  </span>
                </DropdownMenu.Item>
              ))}
            </>
          ) : null}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

export function StudioTip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content className="rx-tooltip" sideOffset={6}>
          {label}
          <Tooltip.Arrow className="rx-tooltip-arrow" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}
