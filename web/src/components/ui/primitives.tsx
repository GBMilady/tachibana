// Unified Tachibana UI Component Kit: canonical themed primitives (`UiButton`, `UiBadge`,
// `UiCard`, `UiCardHead`, `UiEmptyState`, `UiField`) styled strictly with the 18-theme
// CSS custom properties (`var(--*)` / `color-mix(...)`, zero raw colors).

import type { ButtonHTMLAttributes, ReactNode } from "react";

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
