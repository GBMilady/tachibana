// Production Sign-In Gate rendered when connected to `tachibana serve` without an active session.
// Supports both Argon2id username/password sign-in and scoped Bearer API key (`tch_...`) exchange.

import { useState } from "react";
import { authState, loginWithApiKey, loginWithPassword } from "../bus/auth";
import { useStore } from "../store/store";

export function LoginGate({ onSuccess }: { onSuccess: () => void }) {
  const auth = useStore(authState);
  const [tab, setTab] = useState<"password" | "token">("password");
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function onSubmit(): Promise<void> {
    setError("");
    setBusy(true);
    try {
      const res =
        tab === "password"
          ? await loginWithPassword(username.trim(), password)
          : await loginWithApiKey(apiKey.trim());
      if (!res.ok) {
        setError(res.error);
        return;
      }
      setPassword("");
      setApiKey("");
      onSuccess();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login-gate">
      <div className="login-card">
        <div className="login-head">
          <div className="login-brand">TACHIBANA LABS // NAVI CONSOLE</div>
          <h1 className="login-title">Sign in to Tachibana</h1>
          <div className="login-sub">
            {auth.node ? `Node ${auth.node.name} (${auth.node.id})` : "Authenticated network daemon"} · RBAC &amp; Audit active
          </div>
        </div>
        <div className="login-tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === "password"} className={tab === "password" ? "active" : ""} onClick={() => { setTab("password"); setError(""); }}>
            Username &amp; Password
          </button>
          <button type="button" role="tab" aria-selected={tab === "token"} className={tab === "token" ? "active" : ""} onClick={() => { setTab("token"); setError(""); }}>
            Scoped API Key
          </button>
        </div>
        <div
          className="login-form"
          onKeyDown={(e) => {
            if (e.key === "Enter" && !busy) void onSubmit();
          }}
        >
          {tab === "password" ? (
            <>
              <label className="login-field">
                <span>Username</span>
                <input type="text" value={username} autoComplete="username" required onChange={(e) => setUsername(e.target.value)} />
              </label>
              <label className="login-field">
                <span>Password</span>
                <input type="password" value={password} autoComplete="current-password" required onChange={(e) => setPassword(e.target.value)} />
              </label>
            </>
          ) : (
            <label className="login-field">
              <span>Bearer API Key</span>
              <input type="password" value={apiKey} placeholder="tch_..." autoComplete="off" required onChange={(e) => setApiKey(e.target.value)} />
            </label>
          )}
          {error && <div className="login-error" role="alert">{error}</div>}
          <button type="button" className="login-submit" disabled={busy} onClick={() => void onSubmit()}>
            {busy ? "Verifying…" : "Enter Tachibana"}
          </button>
        </div>
        <div className="login-foot">
          Bootstrap credentials print on first start of <code>tachibana serve</code>, or manage users offline with <code>tachibana auth</code>.
        </div>
      </div>
    </div>
  );
}
