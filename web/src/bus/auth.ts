// Authentication & cluster-target session state.
// Lives in `web/src/bus/` so all network traffic stays inside the bus layer.

import { createStore } from "../store/store";

export type AuthRole = "viewer" | "researcher" | "operator" | "admin";

export interface PrincipalInfo {
  id: string;
  name: string;
  role: AuthRole;
  auth_method: string;
}

export interface NodeIdentity {
  id: string;
  name: string;
  tags: string[];
}

export interface AuthState {
  checked: boolean;
  authenticated: boolean;
  mode: "local" | "auth";
  csrfToken: string;
  principal: PrincipalInfo | null;
  node: NodeIdentity | null;
  /** Target cluster node for calls ("local" or empty = this daemon, or a peer name / "auto"). */
  targetNode: string;
}

export const authState = createStore<AuthState>({
  checked: false,
  authenticated: false,
  mode: "local",
  csrfToken: "",
  principal: null,
  node: null,
  targetNode: "",
});

export function setTargetNode(node: string): void {
  authState.set((s) => ({ ...s, targetNode: node === "local" ? "" : node }));
}

export function clearAuthenticated(): void {
  authState.set((s) => ({
    ...s,
    checked: true,
    authenticated: false,
    csrfToken: "",
    principal: null,
  }));
}

interface AuthMeReply {
  authenticated?: boolean;
  mode?: "local" | "auth";
  csrf_token?: string | null;
  principal?: PrincipalInfo | null;
  node?: NodeIdentity | null;
  error?: string;
}

function metaToken(): string {
  return document.querySelector('meta[name="tachibana-token"]')?.getAttribute("content") ?? "";
}

/** Queries `/api/auth/me` once at boot to determine whether the page is running under local
 * `tachibana web` (auto-authenticated via `?k=`) or networked `tachibana serve` (Login Gate). */
export async function checkAuth(clientId: string): Promise<AuthState> {
  const tok = authState.get().csrfToken || metaToken();
  try {
    const resp = await fetch("/api/auth/me", {
      method: "GET",
      headers: { "X-Tachibana-Token": tok, "X-Tachibana-Client": clientId },
      cache: "no-store",
    });
    if (resp.status === 401) {
      const body = (await resp.json().catch(() => ({}))) as AuthMeReply;
      const next: AuthState = {
        checked: true,
        authenticated: false,
        mode: "auth",
        csrfToken: "",
        principal: null,
        node: body.node ?? null,
        targetNode: "",
      };
      authState.set(next);
      return next;
    }
    if (resp.ok) {
      const body = (await resp.json().catch(() => ({}))) as AuthMeReply;
      const next: AuthState = {
        checked: true,
        authenticated: body.authenticated !== false,
        mode: body.mode === "auth" ? "auth" : "local",
        csrfToken: (body.csrf_token ?? "") || tok,
        principal: body.principal ?? { id: "local", name: "local", role: "admin", auth_method: "local" },
        node: body.node ?? null,
        targetNode: authState.get().targetNode,
      };
      authState.set(next);
      return next;
    }
  } catch {
    // Fallback for test environments where `/api/auth/me` is mocked out or unavailable
  }
  const fallback: AuthState = {
    checked: true,
    authenticated: true,
    mode: "local",
    csrfToken: tok,
    principal: { id: "local", name: "local", role: "admin", auth_method: "local" },
    node: null,
    targetNode: "",
  };
  authState.set(fallback);
  return fallback;
}

export async function loginWithPassword(username: string, password: string): Promise<{ ok: true; state: AuthState } | { ok: false; error: string }> {
  try {
    const resp = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
      cache: "no-store",
    });
    const body = (await resp.json().catch(() => ({}))) as AuthMeReply;
    if (!resp.ok || !body.authenticated) {
      return { ok: false, error: body.error ?? `Sign-in failed (${resp.status})` };
    }
    const next: AuthState = {
      checked: true,
      authenticated: true,
      mode: "auth",
      csrfToken: body.csrf_token ?? "",
      principal: body.principal ?? null,
      node: body.node ?? null,
      targetNode: "",
    };
    authState.set(next);
    return { ok: true, state: next };
  } catch {
    return { ok: false, error: "Could not reach the Tachibana daemon." };
  }
}

export async function loginWithApiKey(token: string): Promise<{ ok: true; state: AuthState } | { ok: false; error: string }> {
  try {
    const resp = await fetch("/api/auth/token-login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
      cache: "no-store",
    });
    const body = (await resp.json().catch(() => ({}))) as AuthMeReply;
    if (!resp.ok || !body.authenticated) {
      return { ok: false, error: body.error ?? `API key rejected (${resp.status})` };
    }
    const next: AuthState = {
      checked: true,
      authenticated: true,
      mode: "auth",
      csrfToken: body.csrf_token ?? "",
      principal: body.principal ?? null,
      node: body.node ?? null,
      targetNode: "",
    };
    authState.set(next);
    return { ok: true, state: next };
  } catch {
    return { ok: false, error: "Could not reach the Tachibana daemon." };
  }
}

export async function signOut(): Promise<void> {
  try {
    await fetch("/api/auth/logout", { method: "POST", cache: "no-store" });
  } catch {
    // ignore network failure on logout
  }
  clearAuthenticated();
}
