// Rich AST Markdown + KaTeX math renderer.
// Uses react-markdown (AST-based, zero raw HTML injection) with GFM tables/tasklists and
// KaTeX math rendering. Overrides link and image elements to strictly safe non-navigating
// spans so the page never constructs external addresses or emits anchor/image tags.

import { isValidElement, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import Markdown from "react-markdown";
import type { Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";
import "../../styles/views-markdown.css";

export interface RichMarkdownProps {
  text: string;
  inline?: boolean;
  className?: string;
}

const REMARK_PLUGINS: NonNullable<Parameters<typeof Markdown>[0]["remarkPlugins"]> = [
  remarkGfm,
  remarkMath,
];

const REHYPE_PLUGINS: NonNullable<Parameters<typeof Markdown>[0]["rehypePlugins"]> = [
  [rehypeKatex, { strict: false, throwOnError: false }],
];

const DISALLOWED_ELEMENTS = [
  "iframe",
  "script",
  "object",
  "embed",
  "form",
  "base",
  "link",
  "style",
];

function extractText(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractText).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) {
    return extractText(node.props.children);
  }
  return "";
}

function extractLanguage(node: ReactNode): string {
  if (isValidElement<{ className?: string }>(node)) {
    const cls = typeof node.props.className === "string" ? node.props.className : "";
    const match = /(?:^|\s)language-([^\s]+)/.exec(cls);
    if (match?.[1]) return match[1];
  }
  if (Array.isArray(node)) {
    for (const child of node) {
      const lang = extractLanguage(child);
      if (lang) return lang;
    }
  }
  return "";
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);
  const lang = extractLanguage(children);
  const rawCode = extractText(children).replace(/\n$/, "");

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  const onCopy = () => {
    const clip = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
    if (clip && typeof clip.writeText === "function") {
      void clip.writeText(rawCode).catch(() => undefined);
    }
    setCopied(true);
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      setCopied(false);
    }, 1600);
  };

  return (
    <div className="md-code-block">
      <div className="md-code-head">
        <span className="md-code-lang">{lang || "code"}</span>
        <button
          type="button"
          className="md-code-copy"
          data-copied={copied ? "true" : undefined}
          aria-label={copied ? "Copied code" : "Copy code"}
          onClick={onCopy}
        >
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="md-pre">{children}</pre>
    </div>
  );
}

const BASE_COMPONENTS: Components = {
  a({ href, children }) {
    return (
      <span className="md-link" title={typeof href === "string" ? href : undefined}>
        {children}
      </span>
    );
  },
  img({ alt }) {
    return <span className="md-img-badge">[{alt || "image"}]</span>;
  },
  pre({ children }) {
    return <CodeBlock>{children}</CodeBlock>;
  },
  code({ className, children }) {
    const cls = className ? `md-code ${className}` : "md-code";
    return <code className={cls}>{children}</code>;
  },
  table({ children }) {
    return (
      <div className="md-table-wrap">
        <table className="md-table">{children}</table>
      </div>
    );
  },
};

const INLINE_COMPONENTS: Components = {
  ...BASE_COMPONENTS,
  p({ children }) {
    return <span className="md-inline-p">{children}</span>;
  },
};

export function RichMarkdown({ text, inline = false, className = "" }: RichMarkdownProps) {
  const cls = `${inline ? "rich-md rich-md-inline" : "rich-md"}${className ? ` ${className}` : ""}`;
  const content = (
    <Markdown
      remarkPlugins={REMARK_PLUGINS}
      rehypePlugins={REHYPE_PLUGINS}
      components={inline ? INLINE_COMPONENTS : BASE_COMPONENTS}
      disallowedElements={DISALLOWED_ELEMENTS}
    >
      {text}
    </Markdown>
  );
  return inline ? <span className={cls}>{content}</span> : <div className={cls}>{content}</div>;
}

export default RichMarkdown;
