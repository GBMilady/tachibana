// CodeEditor: lazy-loads CodeMirror 6 (`CodeMirrorEditor`, code-split into the `codemirror`
// chunk with per-request CSP style nonces, live linting, and `@op` autocomplete) while keeping
// a lightweight themed `<pre>` / `<textarea>` skeleton inside `<Suspense>` during chunk load.

import { lazy, Suspense } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { vars } from "../../controls/vars";

export type CodeLanguage = "tachibanascript" | "json" | "markdown";

export interface CodeEditorProps {
  value: string;
  onChange: (next: string) => void;
  language?: CodeLanguage;
  minRows?: number;
  placeholder?: string;
  ariaLabel?: string;
  readOnly?: boolean;
  onRunShortcut?: () => void;
  className?: string;
}

const LazyCodeMirrorEditor = lazy(() => import("./CodeMirrorEditor"));

export function FallbackCodeEditor({
  value,
  onChange,
  language = "tachibanascript",
  minRows = 3,
  placeholder,
  ariaLabel = "Code editor",
  readOnly = false,
  onRunShortcut,
  className = "",
}: CodeEditorProps) {
  const lines = value.split("\n");
  const rowCount = Math.max(minRows, lines.length);

  const onKeyDown = (e: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (onRunShortcut && e.key === "Enter" && (e.shiftKey || e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      onRunShortcut();
      return;
    }
    if (e.key === "Tab" && !readOnly) {
      e.preventDefault();
      const el = e.currentTarget;
      const start = el.selectionStart;
      const end = el.selectionEnd;
      onChange(`${value.slice(0, start)}  ${value.slice(end)}`);
      requestAnimationFrame(() => {
        el.selectionStart = el.selectionEnd = start + 2;
      });
    }
  };

  return (
    <div
      className={`codeed codeed-fallback ${className}`.trim()}
      data-editor="fallback"
      data-lang={language}
      style={vars({ "--code-rows": rowCount })}
    >
      <div className="codeed-gutter mono" aria-hidden="true">
        {lines.map((_, idx) => (
          <div key={idx} className="codeed-ln">
            {idx + 1}
          </div>
        ))}
      </div>
      <div className="codeed-stage">
        {readOnly ? (
          <pre
            className="codeed-fallback-pre mono"
            role="textbox"
            aria-readonly="true"
            aria-label={ariaLabel}
          >
            {value || placeholder || "\u00a0"}
          </pre>
        ) : (
          <textarea
            className="codeed-input codeed-fallback-input mono"
            aria-label={ariaLabel}
            spellCheck={false}
            autoCapitalize="off"
            autoComplete="off"
            autoCorrect="off"
            placeholder={placeholder}
            value={value}
            rows={rowCount}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={onKeyDown}
          />
        )}
        {onRunShortcut ? (
          <span className="codeed-hint" aria-hidden="true">
            Shift+Enter to run
          </span>
        ) : null}
      </div>
    </div>
  );
}

export function CodeEditor(props: CodeEditorProps) {
  return (
    <Suspense fallback={<FallbackCodeEditor {...props} />}>
      <LazyCodeMirrorEditor {...props} />
    </Suspense>
  );
}
