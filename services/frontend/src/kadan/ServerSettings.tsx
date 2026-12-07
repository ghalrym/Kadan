import { useEffect, useState } from "react";
import { ChevronDown, Laptop, Monitor } from "lucide-react";
import {
  getDesktopServerConfig,
  isMobileApp,
  parseKadanPairUri,
  redeemMobilePairing,
  saveDesktopServerConfig,
  testDesktopServerConnection,
  type DesktopServerConfig,
  type RunMode,
  type SavedServer,
  type ServerTestResult,
} from "./desktop";
import ConfirmDialog from "./ConfirmDialog";
import Dialog from "./Dialog";
import ProblemMessage from "./ProblemMessage";
import { retryable } from "./problem";
import { CANT_REACH, checkSummary, connectToComputer, findSaved, normalizeAddress, runLocationLabel } from "./runLocation";
import { Button, Notice } from "./ui";

export { runLocationLabel };

interface Props {
  onConnected: (label: string) => void;
  onClose?: () => void;
  /** Render inline inside a Settings card instead of inside a modal Dialog. */
  inline?: boolean;
}

export default function ServerSettings({ onConnected, onClose, inline = false }: Props) {
  const mobileApp = typeof isMobileApp === "function" && isMobileApp();
  const [config, setConfig] = useState<DesktopServerConfig | null>(null);
  const [mode, setMode] = useState<RunMode>(mobileApp ? "connect" : "host");
  const [host, setHost] = useState("");
  const [label, setLabel] = useState("");
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testResult, setTestResult] = useState<ServerTestResult | null>(null);
  const [error, setError] = useState<unknown>("");
  const [confirmRemove, setConfirmRemove] = useState<SavedServer | null>(null);
  const [openSaved, setOpenSaved] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const loaded = await getDesktopServerConfig();
        setConfig(loaded);
        setMode(mobileApp ? "connect" : (loaded.mode ?? "host"));
        setHost(mobileApp || loaded.mode === "connect" ? loaded.active_host : "");
      } catch (err) {
        setError(err);
      }
    })();
  }, [mobileApp]);

  const saved = config?.saved_servers ?? [];
  const picked = findSaved(saved, host);

  function pickAddress(value: string) {
    setHost(value);
    setTestResult(null);
    setError("");
  }

  async function runTest() {
    const address = normalizeAddress(host);
    if (!address) return;
    setTesting(true);
    setError("");
    setTestResult(null);
    try {
      const result = await testDesktopServerConnection(address);
      if (result.ok) setTestResult(result);
      else setError(retryable({ message: CANT_REACH, detail: result.message }, () => void runTest()));
    } catch (err) {
      setError(retryable(err, () => void runTest()));
    } finally {
      setTesting(false);
    }
  }

  async function apply() {
    setSaving(true);
    setError("");
    try {
      let next: DesktopServerConfig;
      if (!mobileApp && mode === "host") {
        next = await saveDesktopServerConfig({
          mode: "host",
          active_host: config?.active_host ?? "http://127.0.0.1:8000",
          saved_servers: saved,
        });
      } else {
        const pair = mobileApp ? parseKadanPairUri(host) : null;
        if (pair) {
          const result = await redeemMobilePairing(pair);
          setLabel("");
          onConnected(result.label || pair.hostName || "Another computer");
          if (!inline) onClose?.();
          return;
        }
        const outcome = await connectToComputer(host, label, saved);
        if (!outcome.ok) {
          setError(outcome.problem.detail ? retryable(outcome.problem, () => void apply()) : outcome.problem);
          return;
        }
        next = outcome.config;
      }
      setConfig(next);
      setLabel("");
      onConnected(runLocationLabel(next));
      if (!inline) onClose?.();
    } catch (err) {
      setError(err);
    } finally {
      setSaving(false);
    }
  }

  async function removeSaved(id: string) {
    if (!config) return;
    const next = await saveDesktopServerConfig({
      mode: config.mode,
      active_host: config.active_host,
      saved_servers: config.saved_servers.filter((item) => item.id !== id),
    });
    setConfig(next);
  }

  const content = (
    <>
      <form onSubmit={(event) => { event.preventDefault(); void apply(); }}>
        {!mobileApp && (
          <fieldset className="run-mode" disabled={saving}>
            <legend className="sr-only">Where should Kadan run?</legend>
            <label className={mode === "host" ? "selected" : ""}>
              <input type="radio" name="run-mode" checked={mode === "host"} onChange={() => { setMode("host"); setError(""); }} />
              <Laptop size={18} aria-hidden="true" />
              <span>
                <strong>This computer</strong>
                <small>Kadan and its AI models run here. A fast graphics card helps.</small>
              </span>
            </label>
            <label className={mode === "connect" ? "selected" : ""}>
              <input type="radio" name="run-mode" checked={mode === "connect"} onChange={() => { setMode("connect"); setError(""); }} />
              <Monitor size={18} aria-hidden="true" />
              <span>
                <strong>Another computer</strong>
                <small>Use Kadan already running on another computer.</small>
              </span>
            </label>
          </fieldset>
        )}

        {(mobileApp || mode === "connect") && (
          <>
            {saved.length > 0 && (
              <div className="saved-servers">
                <span className="panel-label">Saved computers</span>
                <ul>
                  {saved.map((item) => {
                    const open = openSaved === item.id;
                    return (
                      <li key={item.id} className={picked?.id === item.id ? "active" : ""}>
                        <div className="saved-server-row">
                          <button
                            type="button"
                            className="saved-server-pick"
                            aria-pressed={picked?.id === item.id}
                            disabled={saving}
                            onClick={() => pickAddress(item.host)}
                          >
                            {item.label}
                          </button>
                          <button
                            type="button"
                            className={`icon saved-server-toggle${open ? " open" : ""}`}
                            aria-expanded={open}
                            aria-label={`Show details for ${item.label}`}
                            title="Details"
                            onClick={() => setOpenSaved(open ? null : item.id)}
                          >
                            <ChevronDown size={14} aria-hidden="true" />
                          </button>
                        </div>
                        {open && (
                          <div className="saved-server-details">
                            <code>{item.host}</code>
                            <Button disabled={saving} onClick={() => setConfirmRemove(item)}>Remove</Button>
                          </div>
                        )}
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}

            <label>
              {mobileApp ? "Pairing link or computer address" : "Address from the other computer"}
              <input
                autoFocus={!inline && !mobileApp}
                required
                placeholder={mobileApp ? "Paste link or https://…" : undefined}
                value={host}
                disabled={saving}
                onChange={(event) => pickAddress(event.target.value)}
              />
              <small className="field-hint">
                {mobileApp ? (
                  <>
                    On your computer, open Kadan and go to <strong>Settings → Access from other devices</strong>. Scan
                    the QR code with your camera, or paste the pairing link or address here.
                  </>
                ) : (
                  <>
                    On the other computer, open Kadan and go to <strong>Settings → Access from other devices</strong>. Copy
                    the address shown there.
                  </>
                )}
              </small>
            </label>

            {!picked && (
              <label>
                Computer name (optional)
                <input
                  placeholder="Living room computer"
                  value={label}
                  disabled={saving}
                  onChange={(event) => setLabel(event.target.value)}
                />
              </label>
            )}
          </>
        )}

        <ProblemMessage error={error} about={{ destination: "that computer" }} />

        {mode === "connect" && (
          <details className="server-settings-details">
            <summary>Details</summary>
            <div className="server-settings-details-body">
              <Button disabled={saving || !host.trim()} busy={testing} onClick={() => void runTest()}>
                Check connection
              </Button>
              {testResult?.ok && <Notice tone="success">{checkSummary(testResult)}</Notice>}
            </div>
          </details>
        )}

        <div className="form-actions">
          {!inline && onClose && <Button disabled={saving} onClick={onClose}>Cancel</Button>}
          <Button variant="primary" type="submit" busy={saving} disabled={mode === "connect" && !host.trim()}>
            {mode === "host" ? "Run Kadan here" : "Connect"}
          </Button>
        </div>
      </form>
      {confirmRemove && (
        <ConfirmDialog
          title={`Remove "${confirmRemove.label}"?`}
          message="It comes off your saved list, and you can still connect with its address."
          confirm="Remove"
          onConfirm={() => removeSaved(confirmRemove.id)}
          onClose={() => setConfirmRemove(null)}
        />
      )}
    </>
  );

  if (inline) {
    return <div className="server-settings-inline">{content}</div>;
  }

  return (
    <Dialog
      title={mobileApp ? "Connect to your computer" : "Where should Kadan run?"}
      onClose={onClose ?? (() => {})}
      size="medium"
      className="server-settings"
    >
      {content}
    </Dialog>
  );
}
