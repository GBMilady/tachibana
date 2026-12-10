// The page's lint rules. Beyond the recommended sets, the rules of the design:
//
//   - no name of the core typed by hand: an operation, an action id, a setting key or a
//     local effect is a constant of src/gen/ids.ts (generated from the binary), never a
//     string literal elsewhere;
//   - the network only in src/bus/;
//   - nothing that turns a string into markup or code;
//   - a `style` prop only as `vars(..)` (custom properties).
//
// The Rust side (tests/web_page.rs) scans the source for the last three again, so that
// `cargo test` holds them without Node.

import { readFileSync } from "node:fs";
import react from "eslint-plugin-react";
import reactHooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

// every generated name that could not be an ordinary word: it holds a dot, an underscore
// or a colon (`settings_set`, `display.theme`, `view:arena`). A plain word such as `run`
// or `models` is also a topic and a label, and is checked by its type instead.
const ids = readFileSync(new URL("./src/gen/ids.ts", import.meta.url), "utf8");
const NAMES = new Set([...ids.matchAll(/: "([^"]+)",/g)].map((m) => m[1]).filter((name) => /[._:]/.test(name) && !name.startsWith("$")));

const page = {
  rules: {
    "no-generated-name": {
      meta: { type: "problem", schema: [], messages: { name: "\"{{name}}\" is a name of the core: use the constant of src/gen/ids.ts (OP, ACTION, SETTING, LOCAL, ..)." } },
      create(context) {
        return {
          Literal(node) {
            if (typeof node.value !== "string" || !NAMES.has(node.value)) return;
            const parent = node.parent;
            if (parent.type === "ImportDeclaration" || parent.type === "ExportNamedDeclaration" || parent.type === "ExportAllDeclaration" || parent.type === "TSLiteralType") return;
            context.report({ node, messageId: "name", data: { name: node.value } });
          },
        };
      },
    },
    "style-is-vars": {
      meta: { type: "problem", schema: [], messages: { style: "A `style` prop sets custom properties only: write style={vars({..})}." } },
      create(context) {
        return {
          JSXAttribute(node) {
            if (node.name.name !== "style") return;
            const e = node.value?.type === "JSXExpressionContainer" ? node.value.expression : null;
            if (e?.type === "CallExpression" && e.callee.type === "Identifier" && e.callee.name === "vars") return;
            context.report({ node, messageId: "style" });
          },
        };
      },
    },
  },
};

const network = ["fetch", "XMLHttpRequest", "WebSocket", "EventSource"].map((name) => ({ name, message: "The network is the bus's: call through src/bus/." }));

export default tseslint.config(
  { ignores: ["dist/", "node_modules/", "src/gen/"] },
  ...tseslint.configs.recommended,
  {
    files: ["src/**/*.{ts,tsx}"],
    plugins: { react, "react-hooks": reactHooks, page },
    settings: { react: { version: "detect" } },
    rules: {
      ...react.configs.recommended.rules,
      ...react.configs["jsx-runtime"].rules,
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "error",
      "react/prop-types": "off",
      "react/no-danger": "error",
      "react/no-danger-with-children": "error",
      "react/jsx-no-script-url": "error",
      "react/jsx-no-target-blank": "error",
      "no-eval": "error",
      "no-implied-eval": "error",
      "no-new-func": "error",
      "no-restricted-globals": ["error", ...network],
      "no-restricted-properties": ["error", { property: "innerHTML" }, { property: "outerHTML" }, { property: "insertAdjacentHTML" }, { object: "document", property: "write" }],
      "@typescript-eslint/no-unused-vars": ["error", { argsIgnorePattern: "^_" }],
      "@typescript-eslint/consistent-type-imports": "error",
      "page/no-generated-name": "error",
      "page/style-is-vars": "error",
    },
  },
  {
    // the bus is the one place that talks to the network
    files: ["src/bus/**/*.{ts,tsx}"],
    rules: { "no-restricted-globals": "off" },
  },
);
