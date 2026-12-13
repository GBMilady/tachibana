// Per-request Content-Security-Policy style nonce emitted by the server into
// `<meta name="tachibana-csp-nonce" content="...">` on `GET /`.
// Used by dynamic style-sheet engines (CodeMirror 6 `style-mod`) so `script-src 'self'`
// and `style-src-elem 'self' 'nonce-...'` stay strictly enforced with zero unsafe-inline scripts.

const CSP_NONCE_META = "tachibana-csp-nonce";

export function cspNonce(): string {
  if (typeof document === "undefined") return "";
  const el = document.querySelector(`meta[name="${CSP_NONCE_META}"]`);
  const val = el?.getAttribute("content")?.trim() ?? "";
  return /^[0-9a-f]{16,128}$/i.test(val) ? val : "";
}
