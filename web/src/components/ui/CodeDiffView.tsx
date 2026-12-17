// Lazy-loaded CodeMirror 6 diff viewer (`@codemirror/merge`) for side-by-side (`MergeView`)
// and unified (`unifiedMergeView`) artifact comparisons with JSON syntax highlighting,
// read-only state, per-request CSP style nonces, and 18-theme CSS-variable styling.

import { useEffect, useRef, useState } from "react";
import type { Extension } from "@codemirror/state";
import { cspNonce } from "../../bus/csp";

export type CodeDiffMode = "side-by-side" | "unified";

export interface CodeDiffViewProps {
  original: string;
  modified: string;
  mode?: CodeDiffMode;
  originalLabel?: string;
  modifiedLabel?: string;
  language?: "json" | "text";
  ariaLabel?: string;
  className?: string;
}

async function loadMergeBundle() {
  const [mergeMod, jsonMod, langMod, stateMod, viewMod, lezerMod] = await Promise.all([
    import("@codemirror/merge"),
    import("@codemirror/lang-json"),
    import("@codemirror/language"),
    import("@codemirror/state"),
    import("@codemirror/view"),
    import("@lezer/highlight"),
  ]);
  return { mergeMod, jsonMod, langMod, stateMod, viewMod, lezerMod };
}

export function CodeDiffView({
  original,
  modified,
  mode = "side-by-side",
  originalLabel = "A",
  modifiedLabel = "B",
  language = "json",
  ariaLabel = "Artifact diff",
  className = "",
}: CodeDiffViewProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const parent = hostRef.current;
    if (!parent) return;

    let cancelled = false;
    let cleanupView: (() => void) | null = null;
    setReady(false);

    void loadMergeBundle().then(({ mergeMod, jsonMod, langMod, stateMod, viewMod, lezerMod }) => {
      if (cancelled || !hostRef.current) return;

      const { MergeView, unifiedMergeView } = mergeMod;
      const { json } = jsonMod;
      const { HighlightStyle, syntaxHighlighting } = langMod;
      const { EditorState } = stateMod;
      const { EditorView, lineNumbers } = viewMod;
      const { tags } = lezerMod;

      const diffHighlight = HighlightStyle.define([
        { tag: tags.propertyName, color: "var(--n64)" },
        { tag: tags.string, color: "var(--good)" },
        { tag: tags.number, color: "var(--warn)" },
        { tag: tags.bool, color: "var(--warn)", fontWeight: "600" },
        { tag: tags.null, color: "var(--muted)" },
        { tag: tags.punctuation, color: "var(--muted)" },
      ]);

      const diffTheme = EditorView.theme({
        "&": {
          color: "var(--text)",
          backgroundColor: "var(--surface)",
          fontFamily: "var(--mono)",
          fontSize: "11.5px",
          lineHeight: "18px",
        },
        ".cm-scroller": {
          fontFamily: "var(--mono)",
          lineHeight: "18px",
          overflow: "auto",
        },
        ".cm-content": {
          padding: "6px 0",
        },
        ".cm-line": {
          padding: "0 8px",
        },
        ".cm-gutters": {
          backgroundColor: "color-mix(in srgb, var(--raised) 78%, var(--surface))",
          color: "var(--faint)",
          borderRight: "1px solid var(--rule)",
          fontSize: "10.5px",
          userSelect: "none",
        },
        "&.cm-focused": {
          outline: "none",
        },
      });

      const nonce = cspNonce();
      const baseExtensions: Extension[] = [
        ...(nonce ? [EditorView.cspNonce.of(nonce)] : []),
        diffTheme,
        syntaxHighlighting(diffHighlight),
        lineNumbers(),
        EditorState.readOnly.of(true),
        EditorView.editable.of(false),
        EditorView.lineWrapping,
        ...(language === "json" ? [json()] : []),
      ];

      if (mode === "side-by-side") {
        const mv = new MergeView({
          parent: hostRef.current,
          orientation: "a-b",
          highlightChanges: true,
          gutter: true,
          collapseUnchanged: { margin: 3, minSize: 4 },
          a: {
            doc: original,
            extensions: [
              ...baseExtensions,
              EditorView.contentAttributes.of({ "aria-label": `${ariaLabel} (${originalLabel})` }),
            ],
          },
          b: {
            doc: modified,
            extensions: [
              ...baseExtensions,
              EditorView.contentAttributes.of({ "aria-label": `${ariaLabel} (${modifiedLabel})` }),
            ],
          },
        });
        cleanupView = () => mv.destroy();
      } else {
        const uv = new EditorView({
          parent: hostRef.current,
          state: EditorState.create({
            doc: modified,
            extensions: [
              ...baseExtensions,
              EditorView.contentAttributes.of({ "aria-label": ariaLabel }),
              unifiedMergeView({
                original,
                highlightChanges: true,
                gutter: true,
                mergeControls: false,
                collapseUnchanged: { margin: 3, minSize: 4 },
              }),
            ],
          }),
        });
        cleanupView = () => uv.destroy();
      }

      setReady(true);
    });

    return () => {
      cancelled = true;
      cleanupView?.();
    };
  }, [original, modified, mode, originalLabel, modifiedLabel, language, ariaLabel]);

  return (
    <div
      className={`codediff codediff-${mode} ${className}`.trim()}
      data-diff="codemirror"
      data-diff-mode={mode}
      data-diff-state={ready ? "ready" : "loading"}
    >
      <div className="codediff-head mono">
        {mode === "side-by-side" ? (
          <>
            <span className="codediff-head-side codediff-head-a cut">{originalLabel}</span>
            <span className="codediff-head-side codediff-head-b cut">{modifiedLabel}</span>
          </>
        ) : (
          <span className="codediff-head-unified cut">
            {originalLabel} → {modifiedLabel}
          </span>
        )}
      </div>
      {!ready ? <div className="codediff-loading mono">Loading diff view…</div> : null}
      <div ref={hostRef} className="codediff-host" />
    </div>
  );
}

export default CodeDiffView;
