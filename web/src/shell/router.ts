// Hash deep-link router built on `@tanstack/react-router`'s `createHashHistory`.
// Preserves full backward compatibility with `#/playground`, `#/explore`, `#/lab`, etc.,
// while adding structured search parameters for shareable deep links:
//   - `#/lab?tab=compositor|notebook|schedules|form&op=<op_name>`
//   - `#/explore?model=<id>&mode=lattice|cathedral|stream|neurons|cascade|galaxy`
//   - `#/security?denied=1`

import { createHashHistory } from "@tanstack/react-router";
import type { RouterHistory } from "@tanstack/react-router";

export interface DeepLink {
  route: string;
  params: Record<string, string>;
}

let historySingleton: RouterHistory | null = null;

export function hashHistory(): RouterHistory | null {
  if (typeof window === "undefined") return null;
  if (!historySingleton) {
    historySingleton = createHashHistory();
  }
  return historySingleton;
}

/** Parse a location hash such as `#/lab?tab=compositor&op=trace_flow` into route + params. */
export function parseDeepLink(hash: string): DeepLink {
  const cleaned = hash.replace(/^#\/?/, "");
  const qIdx = cleaned.indexOf("?");
  const route = (qIdx === -1 ? cleaned : cleaned.slice(0, qIdx)).replace(/\/+$/, "").toLowerCase();
  const params: Record<string, string> = {};
  if (qIdx !== -1) {
    const sp = new URLSearchParams(cleaned.slice(qIdx + 1));
    sp.forEach((value, key) => {
      if (key && value) params[key] = value;
    });
  }
  return { route, params };
}

/** Format a route + optional query params into a normalized hash fragment (`#/route?k=v`). */
export function formatDeepLink(route: string, params?: Record<string, string | undefined | null>): string {
  const cleanRoute = route.replace(/^#\/?/, "").replace(/\/+$/, "");
  const sp = new URLSearchParams();
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== "") sp.set(k, v);
    }
  }
  const qs = sp.toString();
  return qs ? `#/${cleanRoute}?${qs}` : `#/${cleanRoute}`;
}

/** Update the current hash deep-link via TanStack Router's hash history without a full reload. */
export function replaceDeepLink(route: string, params?: Record<string, string | undefined | null>): void {
  if (typeof window === "undefined") return;
  const targetHash = formatDeepLink(route, params);
  if (window.location.hash === targetHash) return;
  const hist = hashHistory();
  const path = targetHash.slice(1); // "/route?..."
  if (hist) {
    hist.replace(path);
  } else {
    window.history.replaceState(null, "", targetHash);
  }
}

/** Build a full shareable URL for the current view + deep-link query params. */
export function buildShareableUrl(route: string, params?: Record<string, string | undefined | null>): string {
  const hash = formatDeepLink(route, params);
  if (typeof window === "undefined") return hash;
  const base = `${window.location.origin}${window.location.pathname}`;
  return `${base}${hash}`;
}
