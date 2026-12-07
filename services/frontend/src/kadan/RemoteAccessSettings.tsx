import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Check, ChevronDown, Copy, Laptop, QrCode, RefreshCw, Smartphone } from "lucide-react";
import ConfirmDialog from "./ConfirmDialog";
import ProblemMessage from "./ProblemMessage";
import { PlainError, retryable } from "./problem";
import QrCodeSvg from "./QrCodeSvg";
import { Button, Choice, Loading, Notice, StatusPill } from "./ui";
import TailscaleSetupSection from "./TailscaleSetupSection";
import { buildKadanPairUri, isMobileApp } from "./desktop";
import {
  activeRemoteAddress,
  getRemoteAccessStatus,
  remoteAccessBadge,
  remoteAccessProgress,
  setTailscaleSharing,
  SETUP_STEPS,
  SETUP_STEP_TITLES,
  SHARING_CHOICES,
  sharingIsOn,
  sharingStatusLine,
  startTailscaleLogin,
  type RemoteAccessStatus,
  type SetupStepId,
  type SharingChoice,
  type TailscaleActivation,
  type TailscaleSharingMode,
} from "./remoteAccess";
import {
  changeOwnerPassword,
  createMobilePairingCode,
  deleteOwnerPassword,
  describePasswordProblem,
  formatSessionWhen,
  getAuthStatus,
  lastActiveLabel,
  listOwnerSessions,
  logoutOwner,
  revokeAllOwnerSessions,
  revokeOwnerSession,
  setupOwnerPassword,
  signedOutLabel,
  type MobilePairingCode,
  type OwnerAuthStatus,
  type OwnerSession,
} from "./auth";

interface Props {
  /** Scroll to this section when another screen linked straight to it. */
  autoFocusSection?: boolean;
  /** Set when the person came from Group Chat; shows **Back to Group Chat**. */
  onBackToGroupChat?: () => void;
  /** The address another computer's Kadan uses to reach this one when Tailscale isn't sharing. */
  serverAddress?: string;
}

/** How often the setup checks Tailscale by itself while it waits on the person. */
const AUTO_CHECK_MS = 3000;

function passwordProblem(password: string, confirm: string): string {
  if (password.length < 8) return "Use at least 8 characters.";
  if (password !== confirm) return "Passwords don't match.";
  return "";
}

function PasswordFields({
  password,
  confirm,
  disabled,
  newLabel,
  onPassword,
  onConfirm,
}: {
  password: string;
  confirm: string;
  disabled: boolean;
  newLabel: string;
  onPassword: (value: string) => void;
  onConfirm: (value: string) => void;
}) {
  return (
    <>
      <label className="remote-access-field">
        <span>{newLabel}</span>
        <input
          type="password"
          autoComplete="new-password"
          minLength={8}
          required
          value={password}
          disabled={disabled}
          onChange={(e) => onPassword(e.target.value)}
          placeholder="At least 8 characters"
        />
      </label>
      <label className="remote-access-field">
        <span>Type it again</span>
        <input
          type="password"
          autoComplete="new-password"
          minLength={8}
          required
          value={confirm}
          disabled={disabled}
          onChange={(e) => onConfirm(e.target.value)}
        />
      </label>
    </>
  );
}

/** One address with a Copy button. */
export function AddressCard({ address, children }: { address: string; children: ReactNode }) {
  const [copied, setCopied] = useState(false);
  const [failed, setFailed] = useState(false);
  return (
    <div className="remote-access-address" aria-labelledby="remote-access-address-title">
      <strong id="remote-access-address-title">Your Kadan address</strong>
      <p className="field-hint">{children}</p>
      <div className="settings-copy">
        <code>{address}</code>
        <button
          type="button"
          className="button"
          aria-label="Copy address"
          onClick={() => {
            if (!navigator.clipboard?.writeText) {
              setFailed(true);
              return;
            }
            navigator.clipboard.writeText(address).then(() => {
              setCopied(true);
              setFailed(false);
              setTimeout(() => setCopied(false), 1800);
            }, () => setFailed(true));
          }}
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      {failed && (
        <span className="field-hint" role="alert">Can't copy the address. Select it and copy it.</span>
      )}
    </div>
  );
}

/** Shows a short-lived QR code and pairing link for connecting the Kadan phone app. */
function PairPhoneCard({
  tailscaleAddress,
  lanAddress,
}: {
  tailscaleAddress: string | null;
  lanAddress?: string;
}) {
  const [pairing, setPairing] = useState<MobilePairingCode | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [copied, setCopied] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);

  async function generateCode() {
    setBusy(true);
    setError("");
    setCopied(false);
    setCopyFailed(false);
    try {
      const issued = await createMobilePairingCode();
      setPairing(issued);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  const pairUri = pairing
    ? buildKadanPairUri({
        hostName: pairing.host_name,
        tailscaleUrl: pairing.tailscale_url || tailscaleAddress || "",
        lanUrl: lanAddress && !lanAddress.startsWith("http://127.0.0.1") ? lanAddress : "",
        code: pairing.code,
      })
    : "";

  return (
    <div className="remote-access-pair" aria-labelledby="pair-phone-title">
      <div className="remote-access-pair-head">
        <div>
          <strong id="pair-phone-title">
            <Smartphone size={15} aria-hidden="true" /> Connect a phone
          </strong>
          <p className="field-hint">
            Point your phone’s camera at a QR code to connect the Kadan app without typing an address or password.
          </p>
        </div>
        {!pairing ? (
          <Button variant="primary" busy={busy} busyLabel="Creating…" onClick={() => void generateCode()}>
            <QrCode size={14} aria-hidden="true" />
            Show QR code
          </Button>
        ) : (
          <Button busy={busy} busyLabel="Refreshing…" onClick={() => void generateCode()}>
            <RefreshCw size={14} aria-hidden="true" />
            New code
          </Button>
        )}
      </div>

      <ProblemMessage error={error} onDismiss={() => setError("")} />

      {pairing && pairUri && (
        <div className="remote-access-qr-panel">
          <div className="remote-access-qr-frame">
            <QrCodeSvg value={pairUri} size={192} />
          </div>
          <div className="remote-access-qr-copy">
            <p className="field-hint">
              Scan with your phone’s camera or paste this link in the Kadan app. Works once and expires in 5 minutes.
            </p>
            <div className="remote-access-actions">
              <Button
                onClick={() => {
                  if (!navigator.clipboard?.writeText) {
                    setCopyFailed(true);
                    return;
                  }
                  navigator.clipboard.writeText(pairUri).then(
                    () => {
                      setCopied(true);
                      setCopyFailed(false);
                      setTimeout(() => setCopied(false), 1800);
                    },
                    () => setCopyFailed(true),
                  );
                }}
              >
                {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                {copied ? "Copied" : "Copy link"}
              </Button>
              <Button onClick={() => setPairing(null)}>Hide</Button>
            </div>
            {copyFailed && (
              <span className="field-hint" role="alert">
                Can’t copy here. Scan the QR code with your phone instead.
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

/** The signed-in devices, each with **Sign out**, plus signing them all out at once. */
export function DeviceList({
  sessions,
  isLocal,
  busy,
  onSignOut,
  onSignOutAll,
}: {
  sessions: OwnerSession[];
  isLocal: boolean;
  busy: boolean;
  onSignOut: (session: OwnerSession) => void;
  onSignOutAll: () => void;
}) {
  const others = sessions.filter((s) => !s.current).length;
  return (
    <div className="remote-access-manage-group">
      <div className="remote-access-manage-head">
        <h3>Signed-in devices</h3>
        {sessions.length > 0 && (
          <Button disabled={busy || (!isLocal && others === 0)} onClick={onSignOutAll}>
            {isLocal ? "Sign out all devices" : "Sign out other devices"}
          </Button>
        )}
      </div>
      {sessions.length === 0 ? (
        <p className="field-hint">{isLocal ? "No devices are signed in." : "No other devices are signed in."}</p>
      ) : (
        <ul className="settings-list">
          {sessions.map((session) => (
            <li key={session.id} className="settings-list-item">
              <div className="settings-row">
                <div className="settings-project-info">
                  <Laptop size={15} aria-hidden="true" />
                  <div className="settings-project-text">
                    <div className="remote-access-device-name">
                      <strong>{session.label}</strong>
                      {session.current && <StatusPill tone="ok">This device</StatusPill>}
                    </div>
                    <span className="field-hint">{lastActiveLabel(session)}</span>
                  </div>
                </div>
                <Button disabled={busy} onClick={() => onSignOut(session)}>
                  Sign out
                </Button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function RemoteAccessSettings({
  autoFocusSection = false,
  onBackToGroupChat,
  serverAddress = "",
}: Props) {
  const [auth, setAuth] = useState<OwnerAuthStatus | null>(null);
  const [remote, setRemote] = useState<RemoteAccessStatus | null>(null);
  const [sessions, setSessions] = useState<OwnerSession[]>([]);
  const [loading, setLoading] = useState(true);
  const [checking, setChecking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [tailscaleBusy, setTailscaleBusy] = useState<"login" | TailscaleSharingMode | null>(null);
  const [error, setError] = useState<unknown>("");
  const [notice, setNotice] = useState("");

  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [currentPassword, setCurrentPassword] = useState("");
  const [signOutOthers, setSignOutOthers] = useState(true);
  const [changingPassword, setChangingPassword] = useState(false);
  const [manageOpen, setManageOpen] = useState(false);
  const [confirmTurnOff, setConfirmTurnOff] = useState(false);

  const [waitingForSignIn, setWaitingForSignIn] = useState(false);
  const [authUrl, setAuthUrl] = useState<string | null>(null);
  const [activation, setActivation] = useState<TailscaleActivation | null>(null);
  const [sharingChoice, setSharingChoice] = useState<SharingChoice>(onBackToGroupChat ? "funnel" : "tailnet");

  const sectionRef = useRef<HTMLDivElement>(null);
  const activeRef = useRef(true);

  useEffect(() => {
    activeRef.current = true;
    return () => {
      activeRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!autoFocusSection) return;
    sectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [autoFocusSection]);

  const applyRemote = useCallback((next: RemoteAccessStatus) => {
    setRemote(next);
    if (next.tailscale.state === "connected") {
      setWaitingForSignIn(false);
      setAuthUrl(null);
    } else if (next.tailscale.auth_url) {
      setAuthUrl(next.tailscale.auth_url);
    }
    if (sharingIsOn(next)) setActivation(null);
  }, []);

  /** Loads everything. `quiet` checks run by themselves and keep problems off the screen. */
  const refresh = useCallback(async (quiet = false) => {
    try {
      const remoteRequest = getRemoteAccessStatus();
      remoteRequest.catch(() => {});
      const nextAuth = await getAuthStatus();
      const nextSessions = nextAuth.configured && nextAuth.authenticated ? await listOwnerSessions() : [];
      if (!activeRef.current) return;
      setAuth(nextAuth);
      setSessions(nextSessions);
      // The password and devices stay usable even when Tailscale can't be checked.
      const nextRemote = await remoteRequest;
      if (!activeRef.current) return;
      applyRemote(nextRemote);
      setError("");
    } catch (err) {
      if (activeRef.current && !quiet) setError(retryable(err, () => void refresh()));
    } finally {
      if (activeRef.current) setLoading(false);
    }
  }, [applyRemote]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const passwordSet = auth?.configured ?? false;
  const canManage = remote?.can_manage ?? false;
  const progress = remoteAccessProgress(passwordSet, remote);
  const waitingOnTailscale = canManage && (progress.current === "install" || progress.current === "signin");

  // While the person installs Tailscale or signs in, check by itself, and again when they come back.
  useEffect(() => {
    if (!waitingOnTailscale) return;
    const timer = setInterval(() => void refresh(true), AUTO_CHECK_MS);
    const onFocus = () => void refresh(true);
    window.addEventListener("focus", onFocus);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", onFocus);
    };
  }, [waitingOnTailscale, refresh]);

  function clearPasswordForm() {
    setPassword("");
    setConfirmPassword("");
    setCurrentPassword("");
    setSignOutOthers(true);
    setChangingPassword(false);
  }

  async function run(action: () => Promise<void>, retry?: () => void, describe?: (err: unknown) => unknown) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await action();
    } catch (err) {
      if (activeRef.current) setError(describe ? describe(err) : retry ? retryable(err, retry) : err);
    } finally {
      if (activeRef.current) setBusy(false);
    }
  }

  async function handleCheckNow() {
    setChecking(true);
    await refresh();
    if (activeRef.current) setChecking(false);
  }

  function handleCreatePassword(event: React.FormEvent) {
    event.preventDefault();
    const problem = passwordProblem(password, confirmPassword);
    if (problem) return setError(new PlainError(problem));
    void run(async () => {
      await setupOwnerPassword(password);
      clearPasswordForm();
      setNotice("Kadan password created.");
      await refresh();
    }, undefined, describePasswordProblem);
  }

  function handleChangePassword(event: React.FormEvent) {
    event.preventDefault();
    if (!auth) return;
    const problem = passwordProblem(password, confirmPassword);
    if (problem) return setError(new PlainError(problem));
    if (!auth.is_local && !currentPassword) return setError(new PlainError("Enter your current Kadan password."));
    const others = signOutOthers;
    void run(async () => {
      await changeOwnerPassword({
        current_password: auth.is_local ? undefined : currentPassword,
        new_password: password,
        revoke_other_sessions: others,
      });
      clearPasswordForm();
      setNotice(others ? "Password changed. Your other devices were signed out." : "Password changed.");
      await refresh();
    }, undefined, describePasswordProblem);
  }

  async function handleTurnOff() {
    await deleteOwnerPassword();
    clearPasswordForm();
    setManageOpen(false);
    setNotice("Access from other devices is off.");
    await refresh();
  }

  function handleSignOut(session: OwnerSession) {
    void run(async () => {
      await revokeOwnerSession(session.id);
      if (session.current) {
        await logoutOwner().catch(() => {});
        return;
      }
      setNotice(`Signed out ${session.label}.`);
      await refresh();
    }, () => handleSignOut(session));
  }

  function handleSignOutAll() {
    if (!auth) return;
    const keepCurrent = !auth.is_local;
    void run(async () => {
      const result = await revokeAllOwnerSessions(keepCurrent);
      if (!keepCurrent && !auth.is_local) {
        await logoutOwner().catch(() => {});
        return;
      }
      setNotice(signedOutLabel(result.revoked, !keepCurrent));
      await refresh();
    }, handleSignOutAll);
  }

  async function handleSignIn() {
    setTailscaleBusy("login");
    setError("");
    setNotice("");
    setActivation(null);
    try {
      const result = await startTailscaleLogin();
      if (!activeRef.current) return;
      applyRemote(result.status);
      if (result.auth_url) {
        setAuthUrl(result.auth_url);
        setWaitingForSignIn(true);
        window.open(result.auth_url, "_blank", "noopener,noreferrer");
      } else if (!result.ok) {
        setError(retryable({ message: "Something went wrong.", detail: result.message }, () => void handleSignIn()));
      }
    } catch (err) {
      if (activeRef.current) setError(retryable(err, () => void handleSignIn()));
    } finally {
      if (activeRef.current) setTailscaleBusy(null);
    }
  }

  async function handleSetSharing(mode: TailscaleSharingMode) {
    setTailscaleBusy(mode);
    setError("");
    setNotice("");
    setActivation(null);
    try {
      const result = await setTailscaleSharing(mode);
      if (!activeRef.current) return;
      applyRemote(result.status);
      if (result.ok) {
        if (mode !== "off") setSharingChoice(mode);
      } else if (result.activation_url) {
        setActivation({
          url: result.activation_url,
          kind: result.activation_kind,
          retryMode: mode,
          message: result.message,
        });
      } else {
        setError(retryable({ message: "Something went wrong.", detail: result.message }, () => void handleSetSharing(mode)));
      }
    } catch (err) {
      if (activeRef.current) setError(retryable(err, () => void handleSetSharing(mode)));
    } finally {
      if (activeRef.current) setTailscaleBusy(null);
    }
  }

  const badge = auth ? remoteAccessBadge(progress) : null;
  const ts = remote?.tailscale ?? null;
  const tailscaleAddress = remote && sharingIsOn(remote) ? activeRemoteAddress(remote) : null;
  const address = tailscaleAddress || serverAddress;
  const finished = progress.current === null;
  const stepNumber = progress.current ? SETUP_STEPS.filter((step) => progress.done[step]).length + 1 : 0;

  function currentStep(step: SetupStepId) {
    if (!auth) return null;
    if (step === "password") {
      if (!auth.can_setup) {
        return <p className="field-hint">Create your Kadan password on the computer where Kadan runs.</p>;
      }
      return (
        <form className="remote-access-form" onSubmit={handleCreatePassword}>
          <p className="field-hint">
            {sharingIsOn(remote)
              ? "Create a Kadan password so other devices can sign in."
              : "You'll use it to sign in on your other devices."}
          </p>
          <PasswordFields
            password={password}
            confirm={confirmPassword}
            disabled={busy}
            newLabel="Kadan password"
            onPassword={setPassword}
            onConfirm={setConfirmPassword}
          />
          <div className="remote-access-actions">
            <Button variant="primary" type="submit" busy={busy} disabled={!password || !confirmPassword}>
              Create password
            </Button>
          </div>
        </form>
      );
    }
    if (!remote) return null;
    if (!canManage) {
      return <p className="field-hint">Finish setup in Kadan on the computer where it runs.</p>;
    }
    return (
      <TailscaleSetupSection
        step={step}
        status={remote}
        busy={tailscaleBusy}
        checking={checking}
        waitingForSignIn={waitingForSignIn}
        authUrl={authUrl || ts?.auth_url || null}
        activation={activation}
        sharingChoice={sharingChoice}
        onSharingChoice={setSharingChoice}
        onSignIn={() => void handleSignIn()}
        onTurnOn={(mode) => void handleSetSharing(mode)}
        onCheckNow={() => void handleCheckNow()}
      />
    );
  }

  return (
    <div ref={sectionRef} id="remote-access" className="page-card settings-card remote-access">
      <div className="remote-access-intro">
        <p>Use Kadan from your phone or another computer. Kadan connects your devices through Tailscale, a free app that keeps the connection private.</p>
        {badge && <StatusPill tone={badge.tone}>{badge.label}</StatusPill>}
        {onBackToGroupChat && (
          <Button className="remote-access-back" onClick={onBackToGroupChat}>
            <ArrowLeft size={14} aria-hidden="true" />
            Back to Group Chat
          </Button>
        )}
      </div>

      <ProblemMessage error={error} onDismiss={() => setError("")} />
      {notice && <Notice tone="success" onDismiss={() => setNotice("")}>{notice}</Notice>}

      {loading && !auth ? (
        <Loading />
      ) : !auth ? null : finished && remote ? (
        <p className="remote-access-status">{sharingStatusLine(remote.tailscale.funnel_enabled ? "funnel" : "tailnet")}</p>
      ) : (
        <ol className="remote-access-steps">
          {SETUP_STEPS.filter((step) => progress.done[step]).map((step) => (
            <li key={step} className="remote-access-step is-done">
              <Check size={16} aria-hidden="true" />
              <span>{SETUP_STEP_TITLES[step].done}</span>
            </li>
          ))}
          {progress.current && (
            <li className="remote-access-step is-current" aria-current="step">
              <div className="remote-access-step-head">
                <span className="remote-access-step-count">Step {stepNumber} of {SETUP_STEPS.length}</span>
                <h3>{SETUP_STEP_TITLES[progress.current].todo}</h3>
              </div>
              {currentStep(progress.current)}
            </li>
          )}
        </ol>
      )}

      {auth && passwordSet && address && (
        <AddressCard address={address}>
          {tailscaleAddress ? "On your phone, open this address in your browser or scan the QR code below. On another computer, open Kadan. " : "On another computer on the same network, open Kadan. "}
          Under <strong>Where should Kadan run?</strong>, choose <strong>Another computer</strong> and paste{" "}
          {tailscaleAddress ? "the address" : "this address"} into <strong>Address from the other computer</strong>.
        </AddressCard>
      )}

      {auth &&
        passwordSet &&
        Boolean(tailscaleAddress || (serverAddress && !serverAddress.startsWith("http://127.0.0.1"))) &&
        !(typeof isMobileApp === "function" && isMobileApp()) && (
          <PairPhoneCard tailscaleAddress={tailscaleAddress} lanAddress={serverAddress} />
        )}

      {auth && passwordSet && (
        <div className="remote-access-manage">
          <Button
            className="remote-access-manage-toggle"
            aria-expanded={manageOpen}
            onClick={() => setManageOpen((open) => !open)}
          >
            Manage
            <ChevronDown size={14} aria-hidden="true" className={manageOpen ? "is-open" : undefined} />
          </Button>

          {manageOpen && (
            <div className="remote-access-manage-body">
              {finished && canManage && ts && (
                <div className="remote-access-manage-group">
                  <h3>Who can reach Kadan</h3>
                  <Choice
                    label="Who can reach Kadan"
                    value={ts.funnel_enabled ? "funnel" : "tailnet"}
                    disabled={tailscaleBusy !== null}
                    options={SHARING_CHOICES.map((choice) => ({ value: choice.value, label: choice.label }))}
                    onChange={(mode) => void handleSetSharing(mode)}
                  />
                  <div className="remote-access-actions">
                    <Button
                      busy={tailscaleBusy === "off"}
                      busyLabel="Stopping…"
                      disabled={tailscaleBusy !== null}
                      onClick={() => void handleSetSharing("off")}
                    >
                      Stop sharing
                    </Button>
                  </div>
                </div>
              )}

              <div className="remote-access-manage-group">
                <div className="remote-access-manage-head">
                  <div>
                    <h3>Kadan password</h3>
                    {auth.password_updated_at && (
                      <span className="field-hint">Changed {formatSessionWhen(auth.password_updated_at)}</span>
                    )}
                  </div>
                  {!changingPassword && (
                    <Button
                      disabled={busy}
                      onClick={() => {
                        setChangingPassword(true);
                        setError("");
                        setNotice("");
                      }}
                    >
                      Change password
                    </Button>
                  )}
                </div>
                {changingPassword && (
                  <form className="remote-access-form remote-access-subpanel" onSubmit={handleChangePassword}>
                    {!auth.is_local && (
                      <label className="remote-access-field">
                        <span>Current password</span>
                        <input
                          type="password"
                          autoComplete="current-password"
                          required
                          value={currentPassword}
                          disabled={busy}
                          onChange={(e) => setCurrentPassword(e.target.value)}
                        />
                      </label>
                    )}
                    <PasswordFields
                      password={password}
                      confirm={confirmPassword}
                      disabled={busy}
                      newLabel="New password"
                      onPassword={setPassword}
                      onConfirm={setConfirmPassword}
                    />
                    <label className="remote-access-checkbox">
                      <input
                        type="checkbox"
                        checked={signOutOthers}
                        disabled={busy}
                        onChange={(e) => setSignOutOthers(e.target.checked)}
                      />
                      <span>Sign out all other devices</span>
                    </label>
                    <div className="remote-access-actions">
                      <Button variant="primary" type="submit" busy={busy} disabled={!password || !confirmPassword}>
                        Save password
                      </Button>
                      <Button disabled={busy} onClick={clearPasswordForm}>
                        Cancel
                      </Button>
                    </div>
                  </form>
                )}
              </div>

              <DeviceList
                sessions={sessions}
                isLocal={auth.is_local}
                busy={busy}
                onSignOut={handleSignOut}
                onSignOutAll={handleSignOutAll}
              />

              {auth.is_local && (
                <div className="remote-access-danger">
                  <Button variant="danger" disabled={busy} onClick={() => setConfirmTurnOff(true)}>
                    Turn off access from other devices
                  </Button>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {confirmTurnOff && (
        <ConfirmDialog
          title="Turn off access from other devices?"
          message="Every other device will be signed out and can't sign in until you create a new Kadan password."
          confirm="Turn off"
          onConfirm={handleTurnOff}
          onClose={() => setConfirmTurnOff(false)}
        />
      )}
    </div>
  );
}
