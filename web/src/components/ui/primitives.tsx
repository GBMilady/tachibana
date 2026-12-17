// Unified Tachibana UI Component Kit: canonical themed primitives (`UiButton`, `UiInput`,
// `UiSelect`, `UiBadge`, `UiCard`, `UiCardHead`, `UiEmptyState`, `UiField`) plus full
// accessible Radix UI primitives (`UiRadixSelect`, `UiPopover`, `UiTabs`, `UiSwitch`,
// `UiSlider`) styled strictly with the 18-theme CSS custom properties (`var(--*)` /
// `color-mix(...)`, zero raw colors).

import { useId } from "react";
import type {
  ButtonHTMLAttributes,
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
} from "react";
import * as Popover from "@radix-ui/react-popover";
import * as Select from "@radix-ui/react-select";
import * as Slider from "@radix-ui/react-slider";
import * as Switch from "@radix-ui/react-switch";
import * as Tabs from "@radix-ui/react-tabs";
import { Check, ChevronDown, ChevronUp } from "lucide-react";
import "../../styles/views-print.css";

export type UiButtonVariant = "default" | "primary" | "good" | "danger" | "ghost";
export type UiButtonSize = "sm" | "md";

export interface UiButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: UiButtonVariant;
  size?: UiButtonSize;
  active?: boolean;
}

export function UiButton({
  variant = "default",
  size = "md",
  active = false,
  className = "",
  type = "button",
  ...rest
}: UiButtonProps) {
  const cls = [
    "ui-btn",
    variant !== "default" ? `ui-btn-${variant}` : "",
    size === "sm" ? "ui-btn-sm" : "",
    active ? "active" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");
  return <button type={type} className={cls} {...rest} />;
}

export interface UiInputProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "size"> {
  uiSize?: UiButtonSize;
}

export function UiInput({ uiSize = "md", className = "", ...rest }: UiInputProps) {
  const cls = ["ui-input", uiSize === "sm" ? "ui-input-sm" : "", className].filter(Boolean).join(" ");
  return <input className={cls} {...rest} />;
}

export interface UiSelectProps extends Omit<SelectHTMLAttributes<HTMLSelectElement>, "size"> {
  uiSize?: UiButtonSize;
}

export function UiSelect({ uiSize = "md", className = "", ...rest }: UiSelectProps) {
  const cls = ["ui-select", uiSize === "sm" ? "ui-select-sm" : "", className].filter(Boolean).join(" ");
  return <select className={cls} {...rest} />;
}

export type UiBadgeTone = "default" | "accent" | "good" | "warn" | "danger" | "fp32" | "n64";

export function UiBadge({
  tone = "default",
  mono = false,
  className = "",
  children,
}: {
  tone?: UiBadgeTone;
  mono?: boolean;
  className?: string;
  children: ReactNode;
}) {
  const cls = ["ui-badge", tone !== "default" ? `ui-badge-${tone}` : "", mono ? "mono" : "", className]
    .filter(Boolean)
    .join(" ");
  return <span className={cls}>{children}</span>;
}

export function UiCard({ className = "", children }: { className?: string; children: ReactNode }) {
  return <section className={`ui-card ${className}`.trim()}>{children}</section>;
}

export function UiCardHead({
  title,
  meta,
  actions,
}: {
  title: ReactNode;
  meta?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="ui-card-head">
      <div className="ui-card-head-left">
        <span className="ui-card-title">{title}</span>
        {meta ? <span className="ui-card-meta">{meta}</span> : null}
      </div>
      {actions ? <div className="ui-card-actions">{actions}</div> : null}
    </div>
  );
}

export function UiEmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="ui-empty">
      <strong className="ui-empty-title">{title}</strong>
      {description ? <p className="ui-empty-desc">{description}</p> : null}
      {action ? <div className="ui-empty-action">{action}</div> : null}
    </div>
  );
}

export function UiField({
  label,
  hint,
  className = "",
  children,
}: {
  label: ReactNode;
  hint?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <label className={`ui-field ${className}`.trim()}>
      <span className="ui-field-lbl">{label}</span>
      {children}
      {hint ? <span className="ui-field-hint">{hint}</span> : null}
    </label>
  );
}

// ---- Full Themed Radix UI Primitives -----------------------------------------------------------

const EMPTY_SELECT_SENTINEL = "__rx_empty_option__";

function encodeSelectValue(v: string): string {
  return v === "" ? EMPTY_SELECT_SENTINEL : v;
}

function decodeSelectValue(v: string): string {
  return v === EMPTY_SELECT_SENTINEL ? "" : v;
}

export interface UiSelectOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export interface UiRadixSelectProps {
  value: string;
  onValueChange: (value: string) => void;
  options: readonly UiSelectOption[];
  placeholder?: string;
  ariaLabel?: string;
  id?: string;
  disabled?: boolean;
  size?: UiButtonSize;
  className?: string;
  contentClassName?: string;
}

export function UiRadixSelect({
  value,
  onValueChange,
  options,
  placeholder = "Select…",
  ariaLabel,
  id,
  disabled = false,
  size = "md",
  className = "",
  contentClassName = "",
}: UiRadixSelectProps) {
  const triggerCls = ["rx-select-trigger", size === "sm" ? "sm" : "", className].filter(Boolean).join(" ");
  const contentCls = ["rx-select-content", contentClassName].filter(Boolean).join(" ");
  const hasMatch = options.some((o) => o.value === value);
  const encodedValue = hasMatch ? encodeSelectValue(value) : undefined;

  return (
    <Select.Root
      value={encodedValue}
      onValueChange={(next) => onValueChange(decodeSelectValue(next))}
      disabled={disabled}
    >
      <Select.Trigger id={id} className={triggerCls} aria-label={ariaLabel}>
        <Select.Value placeholder={placeholder} />
        <Select.Icon className="rx-select-icon">
          <ChevronDown size={13} aria-hidden="true" />
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Content className={contentCls} position="popper" sideOffset={4}>
          <Select.ScrollUpButton className="rx-select-scroll-btn">
            <ChevronUp size={12} aria-hidden="true" />
          </Select.ScrollUpButton>
          <Select.Viewport className="rx-select-viewport">
            {options.map((opt) => (
              <Select.Item
                key={opt.value}
                value={encodeSelectValue(opt.value)}
                disabled={opt.disabled}
                className="rx-select-item"
              >
                <Select.ItemText>{opt.label}</Select.ItemText>
                <Select.ItemIndicator className="rx-select-check">
                  <Check size={12} aria-hidden="true" />
                </Select.ItemIndicator>
              </Select.Item>
            ))}
          </Select.Viewport>
          <Select.ScrollDownButton className="rx-select-scroll-btn">
            <ChevronDown size={12} aria-hidden="true" />
          </Select.ScrollDownButton>
        </Select.Content>
      </Select.Portal>
    </Select.Root>
  );
}

export interface UiPopoverProps {
  trigger: ReactNode;
  children: ReactNode;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  align?: "start" | "center" | "end";
  side?: "top" | "right" | "bottom" | "left";
  sideOffset?: number;
  className?: string;
  ariaLabel?: string;
}

export function UiPopover({
  trigger,
  children,
  open,
  defaultOpen,
  onOpenChange,
  align = "end",
  side = "bottom",
  sideOffset = 6,
  className = "",
  ariaLabel,
}: UiPopoverProps) {
  const cls = ["rx-popover", className].filter(Boolean).join(" ");
  return (
    <Popover.Root modal={false} open={open} defaultOpen={defaultOpen} onOpenChange={onOpenChange}>
      <Popover.Trigger asChild>{trigger}</Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          className={cls}
          align={align}
          side={side}
          sideOffset={sideOffset}
          aria-label={ariaLabel}
        >
          {children}
          <Popover.Arrow className="rx-popover-arrow" />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

export interface UiTabItem {
  value: string;
  label: ReactNode;
  content?: ReactNode;
  disabled?: boolean;
}

export interface UiTabsProps {
  value?: string;
  defaultValue?: string;
  onValueChange?: (value: string) => void;
  items: readonly UiTabItem[];
  ariaLabel?: string;
  size?: UiButtonSize;
  className?: string;
  listClassName?: string;
  contentClassName?: string;
}

export function UiTabs({
  value,
  defaultValue,
  onValueChange,
  items,
  ariaLabel,
  size = "md",
  className = "",
  listClassName = "",
  contentClassName = "",
}: UiTabsProps) {
  const rootCls = ["rx-tabs", className].filter(Boolean).join(" ");
  const listCls = ["rx-tabs-list", size === "sm" ? "sm" : "", listClassName].filter(Boolean).join(" ");
  const paneCls = ["rx-tabs-content", contentClassName].filter(Boolean).join(" ");
  return (
    <Tabs.Root value={value} defaultValue={defaultValue} onValueChange={onValueChange} className={rootCls}>
      <Tabs.List className={listCls} aria-label={ariaLabel}>
        {items.map((item) => (
          <Tabs.Trigger key={item.value} value={item.value} disabled={item.disabled} className="rx-tabs-trigger">
            {item.label}
          </Tabs.Trigger>
        ))}
      </Tabs.List>
      {items.map((item) =>
        item.content !== undefined ? (
          <Tabs.Content key={item.value} value={item.value} className={paneCls}>
            {item.content}
          </Tabs.Content>
        ) : null,
      )}
    </Tabs.Root>
  );
}

export interface UiSwitchProps {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label?: ReactNode;
  id?: string;
  disabled?: boolean;
  ariaLabel?: string;
  className?: string;
}

export function UiSwitch({
  checked,
  onCheckedChange,
  label,
  id,
  disabled = false,
  ariaLabel,
  className = "",
}: UiSwitchProps) {
  const autoId = useId();
  const switchId = id ?? autoId;
  const control = (
    <Switch.Root
      id={switchId}
      checked={checked}
      onCheckedChange={onCheckedChange}
      disabled={disabled}
      aria-label={label ? undefined : ariaLabel}
      className={label ? "rx-switch" : ["rx-switch", className].filter(Boolean).join(" ")}
    >
      <Switch.Thumb className="rx-switch-thumb" />
    </Switch.Root>
  );
  if (!label) return control;
  return (
    <label htmlFor={switchId} className={["rx-switch-wrap", className].filter(Boolean).join(" ")}>
      {control}
      <span className="rx-switch-lbl">{label}</span>
    </label>
  );
}

export interface UiSliderProps {
  value: number[];
  onValueChange: (value: number[]) => void;
  onValueCommit?: (value: number[]) => void;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
  ariaLabel?: string;
  className?: string;
}

export function UiSlider({
  value,
  onValueChange,
  onValueCommit,
  min = 0,
  max = 100,
  step = 1,
  disabled = false,
  ariaLabel,
  className = "",
}: UiSliderProps) {
  const cls = ["rx-slider", className].filter(Boolean).join(" ");
  return (
    <Slider.Root
      className={cls}
      value={value}
      onValueChange={onValueChange}
      onValueCommit={onValueCommit}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
    >
      <Slider.Track className="rx-slider-track">
        <Slider.Range className="rx-slider-range" />
      </Slider.Track>
      {value.map((_, i) => (
        <Slider.Thumb key={i} className="rx-slider-thumb" aria-label={ariaLabel} />
      ))}
    </Slider.Root>
  );
}
