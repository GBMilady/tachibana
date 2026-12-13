// CodeEditor: lazy-loads CodeMirror 6 (`CodeMirrorEditor`, code-split into the `codemirror`
// chunk with per-request CSP style nonces and live 128-op `@op` autocomplete) while keeping a
// zero-latency pure-React fallback inside `<Suspense>` during chunk load.

import { lazy, Suspense, useMemo, useRef } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { vars } from "../../controls/vars";

export type CodeLanguage = "tachibanascript" | "json";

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

interface TokenSpan {
  kind: "plain" | "kw" | "fn" | "str" | "num" | "comment" | "op" | "key";
  text: string;
}

const TS_KEYWORDS = new Set([
  "let",
  "const",
  "for",
  "in",
  "if",
  "else",
  "fn",
  "return",
  "true",
  "false",
  "null",
  "emit",
  "print",
  "assert",
  "artifact",
  "op",
  "on",
  "import",
  "export",
]);

function tokenizeLine(line: string, lang: CodeLanguage): TokenSpan[] {
  const out: TokenSpan[] = [];
  let i = 0;
  const n = line.length;

  while (i < n) {
    const ch = line[i]!;

    if (lang === "tachibanascript" && (ch === "#" || (ch === "/" && line[i + 1] === "/"))) {
      out.push({ kind: "comment", text: line.slice(i) });
      break;
    }

    if (ch === '"' || (lang === "tachibanascript" && ch === "'")) {
      const quote = ch;
      let j = i + 1;
      while (j < n) {
        if (line[j] === "\\" && j + 1 < n) {
          j += 2;
          continue;
        }
        if (line[j] === quote) {
          j += 1;
          break;
        }
        j += 1;
      }
      const raw = line.slice(i, j);
      const rest = line.slice(j).trimStart();
      const kind = lang === "json" && rest.startsWith(":") ? "key" : "str";
      out.push({ kind, text: raw });
      i = j;
      continue;
    }

    if (lang === "tachibanascript" && ch === "@" && i + 1 < n && /[A-Za-z_]/.test(line[i + 1]!)) {
      let j = i + 2;
      while (j < n && /[A-Za-z0-9_]/.test(line[j]!)) j += 1;
      out.push({ kind: "fn", text: line.slice(i, j) });
      i = j;
      continue;
    }

    if (/[0-9]/.test(ch) || (ch === "-" && i + 1 < n && /[0-9]/.test(line[i + 1]!))) {
      let j = i + 1;
      while (j < n && /[0-9._eE+-]/.test(line[j]!)) j += 1;
      out.push({ kind: "num", text: line.slice(i, j) });
      i = j;
      continue;
    }

    if (/[A-Za-z_]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_.]/.test(line[j]!)) j += 1;
      const word = line.slice(i, j);
      if (lang === "json") {
        const kind = word === "true" || word === "false" || word === "null" ? "kw" : "plain";
        out.push({ kind, text: word });
      } else if (TS_KEYWORDS.has(word)) {
        out.push({ kind: "kw", text: word });
      } else if (line[j] === "(") {
        out.push({ kind: "fn", text: word });
      } else {
        out.push({ kind: "plain", text: word });
      }
      i = j;
      continue;
    }

    if ("{}[]():,=+-*/<>!&|;".includes(ch)) {
      out.push({ kind: "op", text: ch });
      i += 1;
      continue;
    }

    let j = i + 1;
    while (j < n && !/[A-Za-z0-9_@"'#/{}[\]():,=+-]/.test(line[j]!)) j += 1;
    out.push({ kind: "plain", text: line.slice(i, j) });
    i = j;
  }

  return out;
}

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
  const preRef = useRef<HTMLPreElement | null>(null);
  const gutterRef = useRef<HTMLDivElement | null>(null);

  const lines = useMemo(() => value.split("\n"), [value]);
  const highlighted = useMemo(() => lines.map((line) => tokenizeLine(line, language)), [lines, language]);
  const rowCount = Math.max(minRows, lines.length);

  const syncScroll = (target: HTMLTextAreaElement) => {
    if (preRef.current) {
      preRef.current.scrollTop = target.scrollTop;
      preRef.current.scrollLeft = target.scrollLeft;
    }
    if (gutterRef.current) {
      gutterRef.current.scrollTop = target.scrollTop;
    }
  };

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
      const next = `${value.slice(0, start)}  ${value.slice(end)}`;
      onChange(next);
      requestAnimationFrame(() => {
        el.selectionStart = el.selectionEnd = start + 2;
      });
    }
  };

  return (
    <div className={`codeed ${className}`.trim()} style={vars({ "--code-rows": rowCount })}>
      <div ref={gutterRef} className="codeed-gutter mono" aria-hidden="true">
        {lines.map((_, idx) => (
          <div key={idx} className="codeed-ln">
            {idx + 1}
          </div>
        ))}
      </div>
      <div className="codeed-stage">
        <pre ref={preRef} className="codeed-pre mono" aria-hidden="true">
          {highlighted.map((spans, li) => (
            <div key={li} className="codeed-line">
              {spans.length === 0
                ? "\u00a0"
                : spans.map((sp, si) => (
                    <span key={si} className={`tok-${sp.kind}`}>
                      {sp.text}
                    </span>
                  ))}
            </div>
          ))}
        </pre>
        <textarea
          className="codeed-input mono"
          aria-label={ariaLabel}
          spellCheck={false}
          autoCapitalize="off"
          autoComplete="off"
          autoCorrect="off"
          readOnly={readOnly}
          placeholder={placeholder}
          value={value}
          rows={rowCount}
          onChange={(e) => onChange(e.target.value)}
          onScroll={(e) => syncScroll(e.currentTarget)}
          onKeyDown={onKeyDown}
        />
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
