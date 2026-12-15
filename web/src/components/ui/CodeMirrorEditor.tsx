// Lazy-loaded CodeMirror 6 IDE editor for TachibanaScript and JSON.
// - Per-request CSP style nonce via `EditorView.cspNonce.of(cspNonce())` (zero unsafe-inline scripts)
// - Full 18-theme CSS-variable styling (`var(--*)` / `color-mix(...)`, zero raw colors)
// - Custom TachibanaScript StreamLanguage tokenizer (`@op`, keywords, builtins, comments, strings, numbers)
// - Live `@op` autocomplete backed by the typed operation registry (`tables.get()?.ops`)
// - Shift+Enter / Cmd+Enter execution keymap, Tab indentation, bracket matching, code folding, Mod+F search

import { useEffect, useRef } from "react";
import { autocompletion, closeBrackets, closeBracketsKeymap, completionKeymap } from "@codemirror/autocomplete";
import type { Completion, CompletionContext, CompletionResult } from "@codemirror/autocomplete";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { json } from "@codemirror/lang-json";
import { bracketMatching, foldGutter, foldKeymap, HighlightStyle, indentOnInput, StreamLanguage, syntaxHighlighting } from "@codemirror/language";
import type { StreamParser } from "@codemirror/language";
import { highlightSelectionMatches, searchKeymap } from "@codemirror/search";
import { Compartment, EditorState, Prec } from "@codemirror/state";
import type { Extension } from "@codemirror/state";
import { dropCursor, drawSelection, EditorView, highlightActiveLine, highlightActiveLineGutter, keymap, lineNumbers, placeholder as cmPlaceholder } from "@codemirror/view";
import { tags } from "@lezer/highlight";
import { cspNonce } from "../../bus/csp";
import { vars } from "../../controls/vars";
import { useStore } from "../../store/store";
import { tables } from "../../store/tables";
import type { CodeEditorProps, CodeLanguage } from "./CodeEditor";

const TS_KEYWORDS = new Set([
  "let",
  "const",
  "for",
  "in",
  "if",
  "else",
  "fn",
  "return",
  "emit",
  "print",
  "assert",
  "artifact",
  "op",
  "on",
  "import",
  "export",
]);

const TS_ATOMS = new Set(["true", "false", "null"]);

const TS_BUILTINS: Completion[] = [
  { label: "emit", type: "keyword", detail: "builtin", info: "Emit a value into the cell/script output.", apply: "emit()" },
  { label: "print", type: "keyword", detail: "builtin", info: "Print a debug line to cell stdout.", apply: "print()" },
  { label: "assert", type: "keyword", detail: "builtin", info: "Assert a boolean condition.", apply: "assert()" },
  { label: "artifact", type: "keyword", detail: "builtin", info: "Register a named artifact URI.", apply: "artifact()" },
  { label: "len", type: "function", detail: "builtin", info: "Length of array, string, or object.", apply: "len()" },
  { label: "keys", type: "function", detail: "builtin", info: "Sorted keys of an object.", apply: "keys()" },
  { label: "values", type: "function", detail: "builtin", info: "Values of an object.", apply: "values()" },
  { label: "range", type: "function", detail: "builtin", info: "Integer sequence range(start, end).", apply: "range()" },
  { label: "round", type: "function", detail: "builtin", info: "Round number to precision.", apply: "round()" },
  { label: "min", type: "function", detail: "builtin", info: "Minimum of values.", apply: "min()" },
  { label: "max", type: "function", detail: "builtin", info: "Maximum of values.", apply: "max()" },
  { label: "sum", type: "function", detail: "builtin", info: "Sum of numeric array.", apply: "sum()" },
  { label: "let", type: "keyword", detail: "statement", info: "Bind a variable in the stateful kernel." },
  { label: "for", type: "keyword", detail: "statement", info: "Loop over an array or range." },
];

const tachibanaStreamParser: StreamParser<null> = {
  startState: () => null,
  token(stream) {
    if (stream.eatSpace()) return null;

    // Comments (# or //)
    if (stream.peek() === "#" || stream.match("//")) {
      stream.skipToEnd();
      return "lineComment";
    }

    // Quoted strings ("..." or '...')
    const ch = stream.peek();
    if (ch === '"' || ch === "'") {
      const quote = stream.next();
      let escaped = false;
      while (!stream.eol()) {
        const c = stream.next();
        if (escaped) {
          escaped = false;
        } else if (c === "\\") {
          escaped = true;
        } else if (c === quote) {
          break;
        }
      }
      return "string";
    }

    // @op_name invocation
    if (stream.match(/^@[A-Za-z_][A-Za-z0-9_]*/)) {
      return "variableName.special";
    }

    // Numbers
    if (stream.match(/^-?(?:0x[0-9a-fA-F]+|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)/)) {
      return "number";
    }

    // Identifiers, keywords, atoms, function calls
    if (stream.match(/^[A-Za-z_][A-Za-z0-9_]*/)) {
      const word = stream.current();
      if (TS_KEYWORDS.has(word)) return "keyword";
      if (TS_ATOMS.has(word)) return "atom";
      if (stream.peek() === "(") return "variableName.function";
      return "variableName";
    }

    // Operators & punctuation
    if (stream.match(/^(?:==|!=|<=|>=|&&|\|\||=>|->|[+\-*/%=<>!&|?:.,;{}()[\]])/)) {
      return "operator";
    }

    stream.next();
    return null;
  },
};

export const tachibanaScriptLanguage = StreamLanguage.define(tachibanaStreamParser);

/** Live autocomplete source for Tachibana `@ops` + TachibanaScript built-ins. */
export function tachibanaCompletions(context: CompletionContext): CompletionResult | null {
  // Match `@op_prefix` first (highest priority, auto-triggers immediately after `@`)
  const opMatch = context.matchBefore(/@[A-Za-z0-9_]*/);
  if (opMatch) {
    const describe = tables.get();
    const ops = describe?.ops ?? [];
    const options: Completion[] = ops.map((op) => ({
      label: `@${op.name}`,
      type: "function",
      detail: describe?.groups[op.group] ?? "op",
      info: op.summary,
      apply(view, _completion, from, to) {
        const insert = `@${op.name}()`;
        view.dispatch({
          changes: { from, to, insert },
          selection: { anchor: from + insert.length - 1 },
        });
      },
    }));
    if (options.length === 0) return null;
    return {
      from: opMatch.from,
      options,
      validFor: /^@[A-Za-z0-9_]*$/,
    };
  }

  // Match plain identifiers (builtins & keywords)
  const word = context.matchBefore(/[A-Za-z_][A-Za-z0-9_]*/);
  if (!word || (word.from === word.to && !context.explicit)) return null;
  return {
    from: word.from,
    options: TS_BUILTINS,
    validFor: /^[A-Za-z_][A-Za-z0-9_]*$/,
  };
}

const tachibanaHighlight = HighlightStyle.define([
  { tag: tags.keyword, color: "var(--accent)", fontWeight: "600" },
  { tag: tags.atom, color: "var(--warn)", fontWeight: "600" },
  { tag: tags.special(tags.variableName), color: "var(--fp32)", fontWeight: "600" },
  { tag: tags.function(tags.variableName), color: "var(--fp32)" },
  { tag: tags.propertyName, color: "var(--n64)" },
  { tag: tags.string, color: "var(--good)" },
  { tag: tags.number, color: "var(--warn)" },
  { tag: tags.bool, color: "var(--warn)" },
  { tag: tags.null, color: "var(--muted)" },
  { tag: tags.lineComment, color: "var(--faint)", fontStyle: "italic" },
  { tag: tags.comment, color: "var(--faint)", fontStyle: "italic" },
  { tag: tags.operator, color: "var(--muted)" },
  { tag: tags.punctuation, color: "var(--muted)" },
  { tag: tags.variableName, color: "var(--text)" },
]);

const tachibanaTheme = EditorView.theme({
  "&": {
    color: "var(--text)",
    backgroundColor: "var(--surface)",
    fontFamily: "var(--mono)",
    fontSize: "12px",
    lineHeight: "19px",
    minHeight: "calc(var(--code-rows, 3) * 19px + 14px)",
  },
  ".cm-scroller": {
    fontFamily: "var(--mono)",
    lineHeight: "19px",
    overflow: "auto",
  },
  ".cm-content": {
    padding: "7px 0",
    caretColor: "var(--accent)",
    minHeight: "calc(var(--code-rows, 3) * 19px + 14px)",
  },
  ".cm-line": {
    padding: "0 10px",
  },
  ".cm-cursor, .cm-dropCursor": {
    borderLeftColor: "var(--accent)",
    borderLeftWidth: "1.5px",
  },
  "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground, .cm-content ::selection": {
    backgroundColor: "var(--sel)",
  },
  ".cm-gutters": {
    backgroundColor: "color-mix(in srgb, var(--raised) 78%, var(--surface))",
    color: "var(--faint)",
    borderRight: "1px solid var(--rule)",
    fontSize: "11px",
    userSelect: "none",
  },
  ".cm-activeLineGutter": {
    backgroundColor: "color-mix(in srgb, var(--accent) 12%, var(--raised))",
    color: "var(--text)",
  },
  ".cm-activeLine": {
    backgroundColor: "color-mix(in srgb, var(--accent) 6%, transparent)",
  },
  ".cm-foldPlaceholder": {
    backgroundColor: "var(--raised)",
    border: "1px solid var(--rule)",
    color: "var(--muted)",
    borderRadius: "3px",
    padding: "0 4px",
  },
  ".cm-matchingBracket": {
    backgroundColor: "color-mix(in srgb, var(--accent) 20%, transparent)",
    outline: "1px solid color-mix(in srgb, var(--accent) 55%, transparent)",
  },
  ".cm-tooltip": {
    backgroundColor: "var(--raised)",
    border: "1px solid var(--rule)",
    borderRadius: "var(--ctl-r, 4px)",
    color: "var(--text)",
    boxShadow: "0 10px 26px var(--float-shadow)",
  },
  ".cm-tooltip-autocomplete > ul": {
    fontFamily: "var(--mono)",
    fontSize: "11.5px",
    maxHeight: "220px",
  },
  ".cm-tooltip-autocomplete > ul > li": {
    padding: "3px 8px",
  },
  ".cm-tooltip-autocomplete > ul > li[aria-selected]": {
    backgroundColor: "var(--sel)",
    color: "var(--text)",
  },
  ".cm-completionDetail": {
    color: "var(--muted)",
    fontSize: "10.5px",
    marginLeft: "8px",
  },
  ".cm-completionInfo": {
    backgroundColor: "var(--surface)",
    border: "1px solid var(--rule)",
    color: "var(--muted)",
    fontSize: "11px",
    padding: "6px 8px",
  },
  ".cm-panels": {
    backgroundColor: "var(--raised)",
    color: "var(--text)",
    borderTop: "1px solid var(--rule)",
  },
  ".cm-search input, .cm-search button": {
    fontFamily: "var(--mono)",
    fontSize: "11px",
    backgroundColor: "var(--surface)",
    color: "var(--text)",
    border: "1px solid var(--rule)",
    borderRadius: "3px",
  },
});

function languageExtensions(lang: CodeLanguage): Extension {
  if (lang === "json") return [json()];
  return [
    tachibanaScriptLanguage,
    autocompletion({
      override: [tachibanaCompletions],
      activateOnTyping: true,
      maxRenderedOptions: 40,
    }),
  ];
}

export default function CodeMirrorEditor({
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
  const hostRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const onChangeRef = useRef(onChange);
  const onRunRef = useRef(onRunShortcut);
  const langComp = useRef(new Compartment());
  const roComp = useRef(new Compartment());
  const phComp = useRef(new Compartment());
  const ariaComp = useRef(new Compartment());
  const initialValueRef = useRef(value);
  const initialLangRef = useRef(language);
  const initialRoRef = useRef(readOnly);
  const initialPhRef = useRef(placeholder);
  const initialAriaRef = useRef(ariaLabel);

  onChangeRef.current = onChange;
  onRunRef.current = onRunShortcut;

  useEffect(() => {
    const parent = hostRef.current;
    if (!parent) return;

    const nonce = cspNonce();
    const runKeymap = Prec.highest(
      keymap.of([
        {
          key: "Shift-Enter",
          run: () => {
            if (!onRunRef.current) return false;
            onRunRef.current();
            return true;
          },
        },
        {
          key: "Mod-Enter",
          run: () => {
            if (!onRunRef.current) return false;
            onRunRef.current();
            return true;
          },
        },
      ]),
    );

    const extensions: Extension[] = [
      ...(nonce ? [EditorView.cspNonce.of(nonce)] : []),
      tachibanaTheme,
      syntaxHighlighting(tachibanaHighlight),
      lineNumbers(),
      highlightActiveLineGutter(),
      highlightActiveLine(),
      history(),
      foldGutter(),
      drawSelection(),
      dropCursor(),
      indentOnInput(),
      bracketMatching(),
      closeBrackets(),
      highlightSelectionMatches(),
      runKeymap,
      keymap.of([
        ...closeBracketsKeymap,
        ...defaultKeymap,
        ...searchKeymap,
        ...historyKeymap,
        ...foldKeymap,
        ...completionKeymap,
        indentWithTab,
      ]),
      langComp.current.of(languageExtensions(initialLangRef.current)),
      roComp.current.of([EditorState.readOnly.of(initialRoRef.current), EditorView.editable.of(!initialRoRef.current)]),
      phComp.current.of(initialPhRef.current ? cmPlaceholder(initialPhRef.current) : []),
      ariaComp.current.of(EditorView.contentAttributes.of({ "aria-label": initialAriaRef.current, role: "textbox" })),
      EditorView.updateListener.of((update) => {
        if (update.docChanged) {
          onChangeRef.current(update.state.doc.toString());
        }
      }),
    ];

    const view = new EditorView({
      state: EditorState.create({ doc: initialValueRef.current, extensions }),
      parent,
    });
    viewRef.current = view;

    return () => {
      view.destroy();
      viewRef.current = null;
    };
  }, []);

  // Sync external controlled `value` into CodeMirror
  useEffect(() => {
    const view = viewRef.current;
    if (!view) return;
    const current = view.state.doc.toString();
    if (current !== value) {
      view.dispatch({
        changes: { from: 0, to: current.length, insert: value },
      });
    }
  }, [value]);

  // Reconfigure language / readOnly / placeholder / ariaLabel cleanly
  useEffect(() => {
    viewRef.current?.dispatch({ effects: langComp.current.reconfigure(languageExtensions(language)) });
  }, [language]);

  useEffect(() => {
    viewRef.current?.dispatch({
      effects: roComp.current.reconfigure([EditorState.readOnly.of(readOnly), EditorView.editable.of(!readOnly)]),
    });
  }, [readOnly]);

  useEffect(() => {
    viewRef.current?.dispatch({ effects: phComp.current.reconfigure(placeholder ? cmPlaceholder(placeholder) : []) });
  }, [placeholder]);

  useEffect(() => {
    viewRef.current?.dispatch({
      effects: ariaComp.current.reconfigure(EditorView.contentAttributes.of({ "aria-label": ariaLabel, role: "textbox" })),
    });
  }, [ariaLabel]);

  const rowCount = Math.max(minRows, value.split("\n").length);
  const opCount = useStore(tables)?.ops.length ?? 0;

  return (
    <div
      className={`codeed codeed-cm ${className}`.trim()}
      data-editor="codemirror"
      data-lang={language}
      style={vars({ "--code-rows": rowCount })}
    >
      <div ref={hostRef} className="codeed-cm-host" />
      {onRunShortcut ? (
        <span className="codeed-hint" aria-hidden="true">
          {language === "tachibanascript" ? (opCount > 0 ? `@ for ${opCount} ops · ` : "@ for ops · ") : ""}Shift+Enter to run
        </span>
      ) : null}
    </div>
  );
}
