import { useState } from "react";
import { Eye, EyeOff, Lock, Monitor, RefreshCw } from "lucide-react";
import { describePasswordProblem, loginOwner, type OwnerAuthStatus } from "./auth";
import ProblemMessage, { ProblemDetails } from "./ProblemMessage";
import { isDesktopApp } from "./desktop";
import ServerSettings from "./ServerSettings";

interface Props {
  mode: "connecting" | "not_configured" | "signin";
  detail?: string;
  onAuthenticated: (status: OwnerAuthStatus) => void;
  onRetry: () => void;
  onContinueOffline?: () => void;
}

export default function OwnerSignIn({
  mode,
  detail,
  onAuthenticated,
  onRetry,
  onContinueOffline,
}: Props) {
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [serverSettingsOpen, setServerSettingsOpen] = useState(false);
  const desktopMode = isDesktopApp();

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!password) return;
    setBusy(true);
    setError("");
    try {
      const next = await loginOwner(password);
      setPassword("");
      onAuthenticated(next);
    } catch (err) {
      setError(describePasswordProblem(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="owner-auth-screen">
      <main className="owner-auth-card" aria-labelledby="owner-auth-title">
        <div className="owner-auth-brand">
          <span className="logo" aria-hidden="true">
            <i />
            <i />
            <i />
            <i />
          </span>
          <span>Kadan</span>
        </div>

        {mode === "connecting" && (
          <>
            <h1 id="owner-auth-title">Connecting to Kadan…</h1>
            <p className="field-hint">
              Kadan is starting. This usually takes a few seconds.
            </p>
            <ProblemDetails detail={detail} />
            <div className="owner-auth-actions">
              <button type="button" className="button" onClick={onRetry}>
                <RefreshCw size={14} />
                Try again
              </button>
              {desktopMode && onContinueOffline && (
                <button
                  type="button"
                  className="button"
                  onClick={onContinueOffline}
                >
                  Continue to Tasks
                </button>
              )}
              {desktopMode && (
                <button
                  type="button"
                  className="button"
                  onClick={() => setServerSettingsOpen(true)}
                >
                  <Monitor size={14} />
                  Change computer
                </button>
              )}
            </div>
          </>
        )}

        {mode === "not_configured" && (
          <>
            <h1 id="owner-auth-title">Create a Kadan password first</h1>
            <p className="field-hint">
              On the computer where Kadan runs, go to <strong>Settings → Access from other devices</strong>{" "}
              and create a Kadan password. This page updates on its own.
            </p>
            <div className="owner-auth-actions">
              <button type="button" className="button" onClick={onRetry}>
                <RefreshCw size={14} />
                Check now
              </button>
              {desktopMode && onContinueOffline && (
                <button
                  type="button"
                  className="button"
                  onClick={onContinueOffline}
                >
                  Continue to Tasks
                </button>
              )}
              {desktopMode && (
                <button
                  type="button"
                  className="button"
                  onClick={() => setServerSettingsOpen(true)}
                >
                  <Monitor size={14} />
                  Change computer
                </button>
              )}
            </div>
          </>
        )}

        {mode === "signin" && (
          <>
            <h1 id="owner-auth-title">Sign in to Kadan</h1>
            <p className="field-hint">
              Enter your Kadan password.
            </p>

            <ProblemMessage error={error} />

            <form className="owner-auth-form" onSubmit={(e) => void handleSubmit(e)}>
              <label className="owner-auth-field">
                <span>Kadan password</span>
                <div className="owner-auth-password-row">
                  <input
                    type={showPassword ? "text" : "password"}
                    autoComplete="current-password"
                    autoFocus
                    required
                    value={password}
                    disabled={busy}
                    onChange={(event) => setPassword(event.target.value)}
                  />
                  <button
                    type="button"
                    className="icon"
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    title={showPassword ? "Hide password" : "Show password"}
                    onClick={() => setShowPassword((value) => !value)}
                  >
                    {showPassword ? <EyeOff size={15} /> : <Eye size={15} />}
                  </button>
                </div>
              </label>

              <div className="owner-auth-actions">
                <button
                  type="submit"
                  className="primary owner-auth-submit"
                  disabled={busy || !password}
                >
                  <Lock size={14} />
                  {busy ? "Signing in…" : "Sign in"}
                </button>
                {desktopMode && onContinueOffline && (
                  <button
                    type="button"
                    className="button"
                    disabled={busy}
                    onClick={onContinueOffline}
                  >
                    Continue to Tasks
                  </button>
                )}
                {desktopMode && (
                  <button
                    type="button"
                    className="button"
                    disabled={busy}
                    onClick={() => setServerSettingsOpen(true)}
                  >
                    <Monitor size={14} />
                    Change computer
                  </button>
                )}
              </div>
            </form>
          </>
        )}
      </main>

      {serverSettingsOpen && (
        <ServerSettings
          onConnected={() => {
            setServerSettingsOpen(false);
            onRetry();
          }}
          onClose={() => setServerSettingsOpen(false)}
        />
      )}
    </div>
  );
}
