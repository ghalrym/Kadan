import { useCallback, useEffect, useId, useRef, useState } from "react";
import { ArrowUpRight, Check, Copy } from "lucide-react";
import ConfirmDialog from "../ConfirmDialog";
import ProblemMessage, { ProblemDetails } from "../ProblemMessage";
import ProviderIcon from "../ProviderIcon";
import { PlainError, retryable } from "../problem";
import { Button, Loading, StatusPill } from "../ui";
import {
  getHarnessSignIn,
  getWorkSettings,
  harnessStatus,
  listWorkHarnesses,
  signOutHarness,
  startHarnessSignIn,
  submitHarnessSignIn,
  updateWorkSettings,
  type WorkHarness,
  type WorkPermissionMode,
} from "../work";
import { useAppearance } from "../appearance";
import type { SettingsSectionProps } from "./types";

/** How often rows that are not ready check again on their own. */
const RECHECK_MS = 10_000;

/** Where each key-based coding tool's key comes from. */
const KEY_SOURCES: Record<string, string> = {
  antigravity: "Google AI Studio",
  grok: "your xAI account",
};

function isSigningIn(harness: WorkHarness): boolean {
  const { status } = harness.auth;
  return status === "starting" || status === "waiting" || status === "verifying";
}

export default function CodingToolsSection({ desktopMode, onChanged, onOpenSection }: SettingsSectionProps) {
  const [appearance, setAppearance] = useAppearance();
  const [harnesses, setHarnesses] = useState<WorkHarness[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [expandedSignIn, setExpandedSignIn] = useState<string | null>(null);
  const [signInInputs, setSignInInputs] = useState<Record<string, string>>({});
  const [defaultPermissionMode, setDefaultPermissionMode] =
    useState<WorkPermissionMode>("full_auto");
  const [confirmSignOut, setConfirmSignOut] = useState<WorkHarness | null>(null);
  const [copiedCode, setCopiedCode] = useState<string | null>(null);
  const [maxSubagentDepth, setMaxSubagentDepth] = useState<number>(2);
  const [preferKadanSubagents, setPreferKadanSubagents] = useState<boolean>(false);
  const active = useRef(true);
  const inputId = useId();

  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [harnessList, workSettings] = await Promise.all([
        listWorkHarnesses(),
        getWorkSettings().catch(() => ({
          default_permission_mode: "full_auto" as WorkPermissionMode,
          max_subagent_depth: 2,
          prefer_kadan_subagents: false,
          updated_at: null,
        })),
      ]);
      if (!active.current) return;
      setHarnesses(harnessList);
      setDefaultPermissionMode(workSettings.default_permission_mode);
      setMaxSubagentDepth(workSettings.max_subagent_depth ?? 2);
      setPreferKadanSubagents(Boolean(workSettings.prefer_kadan_subagents));
      setError("");
    } catch (err) {
      if (active.current) setError(retryable(err, () => void refresh()));
    } finally {
      if (active.current) setLoading(false);
    }
  }, []);

  /** Checks the rows again in the background, keeping what is shown if the check fails. */
  const recheck = useCallback(async () => {
    try {
      const harnessList = await listWorkHarnesses();
      if (active.current) setHarnesses(harnessList);
    } catch {
      // The next check, or the problem shown by the first load, covers this.
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Rows that are not ready yet (and not mid sign-in, which polls below) recheck by themselves.
  const needsRecheck = harnesses.some(
    (h) => h.auth.status !== "ready" && !isSigningIn(h),
  );
  useEffect(() => {
    if (!needsRecheck) return;
    const timer = setInterval(() => void recheck(), RECHECK_MS);
    const onFocus = () => void recheck();
    window.addEventListener("focus", onFocus);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", onFocus);
    };
  }, [needsRecheck, recheck]);

  useEffect(() => {
    const waiting = harnesses.filter(isSigningIn);
    if (waiting.length === 0) return;
    const timer = setInterval(() => {
      for (const h of waiting) {
        void getHarnessSignIn(h.id)
          .then((nextAuth) => {
            if (!active.current) return;
            setHarnesses((prev) =>
              prev.map((item) => (item.id === h.id ? { ...item, auth: nextAuth } : item)),
            );
            if (nextAuth.status === "ready") {
              setExpandedSignIn((cur) => (cur === h.id ? null : cur));
            }
          })
          .catch(() => {
            // Keep the sign-in steps on screen; the next poll tries again.
          });
      }
    }, 2500);
    return () => clearInterval(timer);
  }, [harnesses]);

  async function handleStartSignIn(harness: WorkHarness) {
    setBusy(true);
    setError("");
    setExpandedSignIn(harness.id);
    try {
      const auth = await startHarnessSignIn(harness.id);
      setHarnesses((prev) =>
        prev.map((item) => (item.id === harness.id ? { ...item, auth } : item)),
      );
      if (auth.authorize_url && auth.login_method !== "api_key") {
        window.open(auth.authorize_url, "_blank", "noopener,noreferrer");
      }
    } catch (err) {
      setError(retryable(err, () => void handleStartSignIn(harness)));
    } finally {
      setBusy(false);
    }
  }

  async function handleSubmitSignIn(harness: WorkHarness) {
    const value = (signInInputs[harness.id] ?? "").trim();
    if (!value) return;
    setBusy(true);
    setError("");
    try {
      const auth = await submitHarnessSignIn(
        harness.id,
        harness.auth.login_method === "oauth_code" ? { code: value } : { credential: value },
      );
      setSignInInputs((prev) => ({ ...prev, [harness.id]: "" }));
      setHarnesses((prev) =>
        prev.map((item) => (item.id === harness.id ? { ...item, auth } : item)),
      );
      if (auth.status === "ready") {
        setExpandedSignIn(null);
      }
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  async function handleSignOut(harness: WorkHarness) {
    const auth = await signOutHarness(harness.id);
    setHarnesses((prev) =>
      prev.map((item) => (item.id === harness.id ? { ...item, auth } : item)),
    );
  }

  async function handleAskFirstChange(askFirst: boolean) {
    const mode: WorkPermissionMode = askFirst ? "ask" : "full_auto";
    if (mode === defaultPermissionMode) return;
    setBusy(true);
    setError("");
    try {
      const updated = await updateWorkSettings({ default_permission_mode: mode });
      setDefaultPermissionMode(updated.default_permission_mode);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleAskFirstChange(askFirst)));
    } finally {
      setBusy(false);
    }
  }

  async function handleMaxSubagentDepthChange(depth: number) {
    if (depth === maxSubagentDepth || depth < 1 || depth > 10) return;
    setBusy(true);
    setError("");
    try {
      const updated = await updateWorkSettings({ max_subagent_depth: depth });
      setMaxSubagentDepth(updated.max_subagent_depth ?? depth);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleMaxSubagentDepthChange(depth)));
    } finally {
      setBusy(false);
    }
  }

  async function handlePreferKadanSubagentsChange(prefer: boolean) {
    if (prefer === preferKadanSubagents) return;
    setBusy(true);
    setError("");
    try {
      const updated = await updateWorkSettings({ prefer_kadan_subagents: prefer });
      setPreferKadanSubagents(Boolean(updated.prefer_kadan_subagents));
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handlePreferKadanSubagentsChange(prefer)));
    } finally {
      setBusy(false);
    }
  }

  async function handleCopyCode(code: string) {
    try {
      await navigator.clipboard.writeText(code);
      setCopiedCode(code);
      setTimeout(() => {
        if (active.current) setCopiedCode((cur) => (cur === code ? null : cur));
      }, 2000);
    } catch {
      setError(new PlainError("Can't copy the code. Select it and copy it."));
    }
  }

  function rowButton(harness: WorkHarness) {
    const status = harnessStatus(harness.auth, harness.installed);
    const local = harness.auth.login_method === "local";
    switch (status.kind) {
      case "ready":
        return local ? null : (
          <Button disabled={busy} onClick={() => setConfirmSignOut(harness)}>
            Sign out
          </Button>
        );
      case "sign_in":
        return (
          <Button variant="primary" disabled={busy} onClick={() => void handleStartSignIn(harness)}>
            Sign in
          </Button>
        );
      case "signing_in":
        return (
          <Button disabled={busy} onClick={() => void handleStartSignIn(harness)}>
            Start over
          </Button>
        );
      case "failed":
        return (
          <Button
            disabled={busy || loading}
            onClick={() => void (local ? refresh() : handleStartSignIn(harness))}
          >
            Try again
          </Button>
        );
      case "model_needed":
        return <Button onClick={() => onOpenSection("ai-models")}>Open AI models</Button>;
      case "getting_ready":
        // Kadan's own tool is waiting on its model download; show where that progress lives.
        return local ? <Button onClick={() => onOpenSection("ai-models")}>See progress</Button> : null;
      default:
        return null;
    }
  }

  function signInSteps(harness: WorkHarness) {
    const { auth } = harness;
    const isKey = auth.login_method === "api_key";
    const needsInput = auth.needs_code || isKey || auth.login_method === "oauth_code";
    const fieldId = `${inputId}-${harness.id}`;
    const value = signInInputs[harness.id] ?? "";
    return (
      <div className="settings-signin-inline">
        {auth.authorize_url && (
          <div className="work-auth-box">
            <a className="button" href={auth.authorize_url} target="_blank" rel="noreferrer">
              {isKey ? "Get a key" : "Open sign-in"}
              <ArrowUpRight size={14} />
            </a>
          </div>
        )}
        {auth.user_code && (
          <div className="settings-signin-code">
            <span className="field-hint">Enter this code on the page that opens.</span>
            <div className="work-auth-box">
              <code className="work-device-code">{auth.user_code}</code>
              <Button onClick={() => void handleCopyCode(auth.user_code ?? "")}>
                {copiedCode === auth.user_code ? <Check size={14} /> : <Copy size={14} />}
                {copiedCode === auth.user_code ? "Copied" : "Copy"}
              </Button>
            </div>
          </div>
        )}
        {needsInput && (
          <form
            className="settings-signin-field"
            onSubmit={(e) => {
              e.preventDefault();
              void handleSubmitSignIn(harness);
            }}
          >
            <label htmlFor={fieldId}>{isKey ? `${harness.display_name} key` : "Sign-in code"}</label>
            <div className="work-auth-submit">
              <input
                id={fieldId}
                type={isKey ? "password" : "text"}
                autoComplete="off"
                value={value}
                aria-describedby={`${fieldId}-hint`}
                onChange={(e) =>
                  setSignInInputs((prev) => ({ ...prev, [harness.id]: e.target.value }))
                }
                disabled={busy}
              />
              <Button variant="primary" type="submit" busy={busy} disabled={!value.trim()}>
                Sign in
              </Button>
            </div>
            <span id={`${fieldId}-hint`} className="field-hint">
              {isKey
                ? `Get a key from ${KEY_SOURCES[harness.id] ?? "the page above"}, then paste it here.`
                : "After you sign in, copy the code from the page and paste it here."}
            </span>
          </form>
        )}
      </div>
    );
  }

  return (
    <>
      <ProblemMessage
        error={error}
        about={{ item: "coding tool" }}
        onDismiss={() => setError("")}
      />

      <section className="page-card settings-card" aria-label="Task preferences">
        <label className="switch-row settings-access-switch">
          <span className="settings-setting-text">
            <strong>Ask me before making changes</strong>
            <span className="field-hint">
              Your coding tool asks before it changes files or runs commands.
            </span>
          </span>
          <input
            type="checkbox"
            role="switch"
            checked={defaultPermissionMode === "ask"}
            disabled={busy || loading}
            onChange={(e) => void handleAskFirstChange(e.target.checked)}
          />
        </label>
        <label className="switch-row settings-access-switch">
          <span className="settings-setting-text">
            <strong>Show each step in tasks</strong>
            <span className="field-hint">
              Lists every command, file change, and thought as a task works. Turn off to fold them into one line you can open. Saved on this device.
            </span>
          </span>
          <input
            type="checkbox"
            role="switch"
            checked={appearance.workSteps === "shown"}
            onChange={(event) => setAppearance({ ...appearance, workSteps: event.target.checked ? "shown" : "collapsed" })}
          />
        </label>
        <div className="switch-row settings-access-switch settings-select-row">
          <label className="settings-setting-text" htmlFor={`${inputId}-helper-depth`}>
            <strong>Helper nesting depth</strong>
            <span className="field-hint">
              How many levels deep helpers can start their own helpers on large tasks.
            </span>
          </label>
          <select
            id={`${inputId}-helper-depth`}
            className="settings-depth-select"
            value={maxSubagentDepth}
            disabled={busy || loading}
            onChange={(e) => void handleMaxSubagentDepthChange(Number(e.target.value))}
          >
            {[1, 2, 3, 4, 5, 6, 8, 10].map((level) => (
              <option key={level} value={level}>
                {level} {level === 1 ? "level" : "levels"}
              </option>
            ))}
          </select>
        </div>
        <label className="switch-row settings-access-switch">
          <span className="settings-setting-text">
            <strong>Prefer Kadan helpers in external coding tools</strong>
            <span className="field-hint">
              Asks Claude Code, Codex, and other tools to start helpers through Kadan so every helper is clickable and can use local models. May change how those tools count usage.
            </span>
          </span>
          <input
            type="checkbox"
            role="switch"
            checked={preferKadanSubagents}
            disabled={busy || loading}
            onChange={(e) => void handlePreferKadanSubagentsChange(e.target.checked)}
          />
        </label>
      </section>

      <section className="page-card settings-card" aria-label="Coding tools">
        {loading && harnesses.length === 0 ? (
          <Loading />
        ) : (
          <ul className="settings-list">
            {harnesses.map((harness) => {
              const status = harnessStatus(harness.auth, harness.installed);
              const showSignIn =
                harness.auth.login_method !== "local" &&
                (status.kind === "signing_in" ||
                  ((status.kind === "sign_in" || status.kind === "failed") &&
                    expandedSignIn === harness.id));
              return (
                <li key={harness.id} className="settings-list-item">
                  <div className="settings-row">
                    <div className="settings-row-main">
                      <ProviderIcon harness={harness.id} size={18} />
                      <strong>{harness.display_name}</strong>
                      <StatusPill tone={status.tone}>{status.label}</StatusPill>
                    </div>
                    <div className="settings-row-actions">{rowButton(harness)}</div>
                  </div>

                  {status.kind === "missing" && (
                    <p className="field-hint settings-row-note">
                      Install {harness.display_name} on {desktopMode ? "this computer" : "the computer running Kadan"}, and Kadan will find it.
                    </p>
                  )}

                  {(status.kind === "failed" || status.kind === "offline") &&
                    harness.auth.message && (
                      <div className="field-hint settings-row-note">
                        <ProblemDetails detail={harness.auth.message} />
                      </div>
                    )}

                  {showSignIn && signInSteps(harness)}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {confirmSignOut && (
        <ConfirmDialog
          title={`Sign out of ${confirmSignOut.display_name}?`}
          message={`Tasks can't use ${confirmSignOut.display_name} until you sign in again.`}
          confirm="Sign out"
          tone="primary"
          onConfirm={() => handleSignOut(confirmSignOut)}
          onClose={() => setConfirmSignOut(null)}
        />
      )}
    </>
  );
}
