// The entry of the page. Everything it shows comes from the server that served it.

import { createRoot } from "react-dom/client";
import { App } from "./shell/App";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "./styles/app.css";

const root = document.getElementById("app");
if (root) createRoot(root).render(<App />);

// `/?selftest=1` drives the page against the server it came from (`selftest/index.ts`).
// The chunk is one the server sends only when it was started with --selftest: anywhere
// else the import fails, and the title says why.
const query = new URLSearchParams(window.location.search);
if (query.has("selftest")) {
  import("./selftest/index")
    .then((m) => m.runSelftest(query.get("reports")))
    .catch(() => {
      document.title = "selftest: not served (start the server with --selftest)";
    });
}
