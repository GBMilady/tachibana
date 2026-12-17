// The build of the page. Everything it writes is a file of its own under dist/assets: the
// server's Content-Security-Policy allows only same-origin script and style, so nothing may
// be inline in the built index.html (no module-preload polyfill, no inlined asset, one
// stylesheet). No source map is written. `/themes.css` is not part of the build: the server
// writes it from its theme table.
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "/",
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    sourcemap: false,
    modulePreload: { polyfill: false },
    assetsInlineLimit: 0,
    cssCodeSplit: false,
    rollupOptions: {
      output: {
        entryFileNames: "assets/app-[hash].js",
        chunkFileNames: "assets/[name]-[hash].js",
        assetFileNames: "assets/app-[hash][extname]",
        manualChunks(id) {
          if (id.includes("node_modules/three")) return "three";
          if (id.includes("node_modules/echarts") || id.includes("node_modules/zrender")) return "echarts";
          if (
            id.includes("node_modules/react-markdown") ||
            id.includes("node_modules/remark-") ||
            id.includes("node_modules/rehype-") ||
            id.includes("node_modules/katex") ||
            id.includes("node_modules/micromark") ||
            id.includes("node_modules/mdast-") ||
            id.includes("node_modules/hast-") ||
            id.includes("node_modules/unified")
          )
            return "markdown";
          if (id.includes("node_modules/@dagrejs")) return "dagre";
          if (id.includes("node_modules/@codemirror") || id.includes("node_modules/@lezer") || id.includes("node_modules/style-mod") || id.includes("node_modules/w3c-keyname") || id.includes("node_modules/crelt")) return "codemirror";
          if (id.includes("node_modules/@xyflow") || id.includes("node_modules/d3-")) return "xyflow";
          if (id.includes("node_modules/@tanstack")) return "tanstack";
          if (id.includes("node_modules/@radix-ui") || id.includes("node_modules/@floating-ui") || id.includes("node_modules/react-resizable-panels")) return "radix";
          return undefined;
        },
      },
    },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    restoreMocks: true,
  },
});
