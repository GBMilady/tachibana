// Non-blocking floating Toast Stack for warning/error/important workbench notifications.
// Styled purely with Tachibana theme CSS variables; works across Studio and Classic modes.

import { X } from "lucide-react";
import { dismissToast, notifications } from "../../store/notifications";
import { useStore } from "../../store/store";

export function ToastStack() {
  const toasts = useStore(notifications, (n) => n.toasts);
  if (toasts.length === 0) return null;

  return (
    <div className="toast-stack" aria-live="polite" aria-label="Notifications">
      {toasts.map((t) => (
        <div key={t.id} className={`toast-item${t.kind ? ` ${t.kind}` : ""}`} role={t.kind === "error" ? "alert" : "status"}>
          <span className="toast-dot" aria-hidden="true" />
          <span className="toast-text">{t.text}</span>
          <button
            type="button"
            className="toast-close"
            aria-label="Dismiss notification"
            onClick={() => dismissToast(t.id)}
          >
            <X size={12} aria-hidden="true" />
          </button>
        </div>
      ))}
    </div>
  );
}
