import { useCallback, useEffect, useState, type ReactNode } from "react";
import { ChevronRight, FolderOpen } from "lucide-react";
import {
  getHostLogs,
  getHostStatus,
  pickDesktopFolder,
  restartHostService,
  saveHostSettings,
  startHost,
  stopHost,
  type HostLogEntry,
  type HostService,
  type HostSettings,
  type HostStatus,
} from "../kadan/desktop";
import { folderBasename } from "../kadan/computers";
import ConfirmDialog from "../kadan/ConfirmDialog";
import { retryable } from "../kadan/problem";
import ProblemMessage, { ProblemDetails } from "../kadan/ProblemMessage";
import { Button, Choice, Loading, Notice, StatusPill, type StatusTone } from "../kadan/ui";

/** Plain names for the parts of Kadan, by the id the desktop app reports. */
export const PART_NAME: Record<HostService["id"], string> = {
  api: "Main service",
  runner: "AI agent",
  worker: "AI models",
};

const PHASE: Record<HostService["phase"], { tone: StatusTone; label: string }> = {
  running: { tone: "ok", label: "Running" },
  starting: { tone: "busy", label: "Starting…" },
  stopped: { tone: "muted", label: "Stopped" },
  error: { tone: "problem", label: "Not working" },
};

/** One line for the whole computer: running, starting, stopped or in trouble. */
export function hostSummary(status: HostStatus["status"]): { tone: StatusTone; label: string } {
  const phases = status.services.map((service) => service.phase);
  if (phases.includes("error")) return { tone: "problem", label: "Part of Kadan isn't working" };
  if (!status.running) return { tone: "muted", label: "Kadan is stopped" };
  if (phases.includes("starting")) return { tone: "busy", label: "Kadan is starting…" };
  if (phases.every((phase) => phase === "running")) return { tone: "ok", label: "Kadan is running on this computer" };
  return { tone: "ok", label: "Kadan is running (some parts stopped)" };
}

/**
 * A collapsed area whose contents only load once it is opened, so closed areas don't
 * keep checking Kadan in the background.
 */
export function Collapsible({ title, hint, className, children }: {
  title: string;
  hint?: string;
  className?: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <details className={`advanced-collapsible ${className ?? ""}`} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>
        <ChevronRight size={16} aria-hidden="true" className="advanced-chevron" />
        <span className="settings-setting-text">
          <strong>{title}</strong>
          {hint && <span className="field-hint">{hint}</span>}
        </span>
      </summary>
      {open && <div className="advanced-collapsible-body">{children}</div>}
    </details>
  );
}

const LOG_SOURCES = [
  { value: "", label: "Everything" },
  { value: "api", label: PART_NAME.api },
  { value: "runner", label: PART_NAME.runner },
  { value: "worker", label: PART_NAME.worker },
];

function Logs() {
  const [service, setService] = useState("");
  const [logs, setLogs] = useState<HostLogEntry[] | null>(null);
  const [error, setError] = useState<unknown>("");
  const load = useCallback(() => {
    getHostLogs(service || undefined).then((rows) => { setLogs(rows); setError(""); }, (failure) => setError(failure));
  }, [service]);
  useEffect(() => {
    load();
    const timer = setInterval(load, 4000);
    return () => clearInterval(timer);
  }, [load]);
  return (
    <>
      <Choice label="Show logs from" value={service} options={LOG_SOURCES} onChange={setService} />
      <ProblemMessage error={error} onRetry={load} />
      <pre className="advanced-logs" aria-live="off">
        {logs?.length ? logs.slice(-300).map((entry) => `${entry.service}: ${entry.line}`).join("\n") : "No logs to show."}
      </pre>
    </>
  );
}

/** The two start-up choices most people care about. Each one saves as soon as it changes. */
function StartupChoices({ settings, onSaved }: { settings: HostSettings; onSaved: () => void }) {
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<unknown>("");

  async function save(change: Partial<HostSettings>) {
    setSaving(true);
    setError("");
    try {
      await saveHostSettings({ ...settings, ...change }, false);
      onSaved();
    } catch (failure) {
      setError(retryable(failure, () => void save(change)));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="advanced-choices">
      <label className="switch-row">
        <span>Open Kadan when I sign in to this computer</span>
        <input type="checkbox" role="switch" checked={settings.launch_at_login} disabled={saving}
          onChange={(event) => void save({ launch_at_login: event.target.checked })} />
      </label>
      <label className="switch-row">
        <span>Start Kadan when I open the app</span>
        <input type="checkbox" role="switch" checked={settings.auto_start_server} disabled={saving}
          onChange={(event) => void save({ auto_start_server: event.target.checked })} />
      </label>
      <ProblemMessage error={error} onDismiss={() => setError("")} />
    </div>
  );
}

type MoreFields = Pick<HostSettings, "data_dir" | "bind_all_interfaces" | "server_port">;

/** Data folder, network access and port. Changing any of them restarts Kadan. */
function MoreOptions({ settings, running, onSaved }: { settings: HostSettings; running: boolean; onSaved: () => void }) {
  const saved: MoreFields = {
    data_dir: settings.data_dir,
    bind_all_interfaces: settings.bind_all_interfaces,
    server_port: settings.server_port,
  };
  const [draft, setDraft] = useState<MoreFields>(saved);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [notice, setNotice] = useState("");
  const [pickError, setPickError] = useState<unknown>("");
  const changed = draft.data_dir !== saved.data_dir
    || draft.bind_all_interfaces !== saved.bind_all_interfaces
    || draft.server_port !== saved.server_port;

  async function save() {
    setSaving(true);
    setError("");
    setNotice("");
    try {
      await saveHostSettings({ ...settings, ...draft }, running);
      setNotice(running ? "Saved. Kadan restarted." : "Saved.");
      onSaved();
    } catch (failure) {
      setError(retryable(failure, () => void save()));
    } finally {
      setSaving(false);
    }
  }

  async function choose() {
    setPickError("");
    try {
      const picked = await pickDesktopFolder();
      if (picked.path) setDraft((current) => ({ ...current, data_dir: picked.path as string }));
    } catch (failure) {
      setPickError(failure);
    }
  }

  return (
    <div className="advanced-more">
      <div className="settings-row advanced-option">
        <div className="settings-setting-text">
          <strong>Where Kadan keeps its data and AI models</strong>
          <span className="field-hint advanced-folder">
            <FolderOpen size={14} aria-hidden="true" />
            {folderBasename(draft.data_dir)}
          </span>
          <ProblemDetails detail={draft.data_dir} />
        </div>
        <button type="button" className="button" disabled={saving} onClick={() => void choose()}>Choose folder</button>
      </div>
      <ProblemMessage error={pickError} onDismiss={() => setPickError("")} />
      <label className="switch-row">
        <span>Let other devices on my network use Kadan</span>
        <input type="checkbox" role="switch" checked={draft.bind_all_interfaces} disabled={saving}
          onChange={(event) => setDraft({ ...draft, bind_all_interfaces: event.target.checked })} />
      </label>
      <label className="settings-row advanced-option">
        <span className="settings-setting-text"><strong>Port</strong></span>
        <input className="advanced-port" type="number" min={1} max={65535} value={draft.server_port} disabled={saving}
          onChange={(event) => setDraft({ ...draft, server_port: Number(event.target.value) || 8000 })} />
      </label>
      <p className="field-hint settings-row-note">
        Saving restarts Kadan if it's running. Files already saved stay in the old folder.
      </p>
      <ProblemMessage error={error} retrying={saving} />
      {notice && <Notice tone="success" onDismiss={() => setNotice("")}>{notice}</Notice>}
      <div className="form-actions">
        <button type="button" disabled={saving || !changed} onClick={() => setDraft(saved)}>Undo changes</button>
        <Button variant="primary" busy={saving} disabled={!changed || !draft.data_dir.trim()} onClick={() => void save()}>
          {running ? "Save and restart" : "Save"}
        </Button>
      </div>
    </div>
  );
}

/** Each part of Kadan with its own controls, plus Stop or Start for all of it. */
function Parts({ host, busy, act, onStop }: {
  host: HostStatus;
  busy: boolean;
  act: (work: () => Promise<unknown>, which?: string) => Promise<void>;
  onStop: () => void;
}) {
  const running = host.status.running;
  return (
    <section className="advanced-group" aria-labelledby="advanced-parts">
      <h4 id="advanced-parts">Parts of Kadan</h4>
      <ul className="settings-list">
        {host.status.services.map((service) => {
          const name = PART_NAME[service.id] ?? service.label;
          const canToggle = running && service.id !== "api";
          const stopped = service.phase === "stopped";
          return (
            <li key={service.id} className="settings-list-item">
              <div className="settings-row">
                <div className="settings-setting-text">
                  <strong>{name}</strong>
                  <ProblemDetails detail={service.message} />
                </div>
                <div className="settings-row-actions">
                  <StatusPill tone={PHASE[service.phase].tone}>{PHASE[service.phase].label}</StatusPill>
                  {canToggle && (
                    stopped ? (
                      <Button aria-label={`Start ${name}`} disabled={busy}
                        onClick={() => void act(() => startHost(service.id))}>
                        Start
                      </Button>
                    ) : (
                      <Button aria-label={`Stop ${name}`} disabled={busy}
                        onClick={() => void act(() => stopHost(service.id))}>
                        Stop
                      </Button>
                    )
                  )}
                  <Button aria-label={`Restart ${name}`} disabled={busy || !running || stopped}
                    onClick={() => void act(() => restartHostService(service.id))}>
                    Restart
                  </Button>
                </div>
              </div>
            </li>
          );
        })}
      </ul>
      <div className="form-actions advanced-parts-actions">
        {running
          ? <Button variant="danger" disabled={busy} onClick={onStop}>Stop Kadan</Button>
          : <Button disabled={busy} onClick={() => void act(() => startHost())}>Start Kadan</Button>}
      </div>
    </section>
  );
}

function Hardware({ hardware }: { hardware: HostStatus["hardware"] }) {
  const gpus = hardware.gpus.map((card) => card.name).join(", ");
  return (
    <section className="advanced-group" aria-labelledby="advanced-hardware">
      <h4 id="advanced-hardware">This computer</h4>
      <dl className="advanced-facts">
        <div><dt>Name</dt><dd>{hardware.hostname}</dd></div>
        <div>
          <dt>Graphics card</dt>
          <dd>{gpus || "No graphics card found. AI models may run slowly or fail to run."}</dd>
        </div>
      </dl>
    </section>
  );
}

/** The collapsed Troubleshooting area. */
export function Troubleshooting({ children }: { children: ReactNode }) {
  return (
    <section className="page-card settings-card advanced-troubleshooting">
      <Collapsible title="Troubleshooting" hint="Restart parts of Kadan, check memory use, and see recent AI activity.">
        {children}
      </Collapsible>
    </section>
  );
}

/**
 * Kadan on this computer, as the Kadan app runs it: one status line with Restart, the
 * start-up choices, More options, and Troubleshooting (which also shows `troubleshooting`).
 */
export default function ThisComputer({ onOpenServerSettings, troubleshooting }: {
  onOpenServerSettings?: () => void;
  troubleshooting: ReactNode;
}) {
  const [host, setHost] = useState<HostStatus | null>(null);
  const [error, setError] = useState<unknown>("");
  const [busyAction, setBusyAction] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [confirmStop, setConfirmStop] = useState(false);

  useEffect(() => {
    let alive = true;
    const load = () => getHostStatus().then(
      (next) => { if (alive) { setHost(next); setError(""); } },
      (failure) => { if (alive) setError(failure); },
    );
    void load();
    const timer = setInterval(load, 3000);
    return () => { alive = false; clearInterval(timer); };
  }, [refresh]);

  const reload = () => setRefresh((value) => value + 1);

  async function act(work: () => Promise<unknown>, which = "part") {
    setBusyAction(which);
    setError("");
    try {
      await work();
      if (typeof window !== "undefined" && typeof CustomEvent !== "undefined") {
        window.dispatchEvent(new CustomEvent("kadan:auth-changed"));
      }
    } catch (failure) {
      setError(retryable(failure, () => void act(work, which)));
    } finally {
      setBusyAction("");
      reload();
    }
  }
  const busy = busyAction !== "";

  if (!host) {
    return (
      <>
        {error
          ? <ProblemMessage error={error} onRetry={reload} />
          : <Loading>Checking this computer…</Loading>}
        <Troubleshooting>{troubleshooting}</Troubleshooting>
      </>
    );
  }

  if (host.mode === "connect") {
    return (
      <>
        <section className="page-card settings-card">
          <div className="settings-row advanced-status">
            <p className="settings-elsewhere-text">Kadan is running on another computer.</p>
            {onOpenServerSettings && <Button onClick={onOpenServerSettings}>Change where Kadan runs</Button>}
          </div>
        </section>
        <Troubleshooting>{troubleshooting}</Troubleshooting>
      </>
    );
  }

  const summary = hostSummary(host.status);
  const running = host.status.running;
  const { data_dir, bind_all_interfaces, server_port } = host.settings;
  return (
    <>
      <section className="page-card settings-card" aria-labelledby="advanced-status">
        <div className="settings-row advanced-status">
          <h3 id="advanced-status" className="advanced-status-title" aria-live="polite">
            <StatusPill tone={summary.tone}>{summary.label}</StatusPill>
          </h3>
          <Button variant="primary" busy={busyAction === "main"} disabled={busy} onClick={() => void act(startHost, "main")}>
            {running ? "Restart" : "Start"}
          </Button>
        </div>
        {!host.status.python_runtime_found && (
          <ProblemMessage error="Part of Kadan is missing. Reinstall Kadan." />
        )}
        <ProblemMessage error={error} onDismiss={() => setError("")} />
        <StartupChoices settings={host.settings} onSaved={reload} />
        <Collapsible title="More options" className="advanced-more-options">
          <MoreOptions key={`${data_dir}|${bind_all_interfaces}|${server_port}`} settings={host.settings} running={running}
            onSaved={reload} />
        </Collapsible>
      </section>
      <Troubleshooting>
        <Parts host={host} busy={busy} act={act} onStop={() => setConfirmStop(true)} />
        <Collapsible title="Logs" hint="Recent messages from Kadan.">
          <Logs />
        </Collapsible>
        <Hardware hardware={host.hardware} />
        {troubleshooting}
      </Troubleshooting>
      {confirmStop && (
        <ConfirmDialog
          title="Stop Kadan?"
          message="Chat stops working until you start Kadan again. Your coding tools on this computer still work."
          confirm="Stop"
          onConfirm={async () => {
            try {
              await stopHost();
              if (typeof window !== "undefined" && typeof CustomEvent !== "undefined") {
                window.dispatchEvent(new CustomEvent("kadan:auth-changed"));
              }
            } finally {
              reload();
            }
          }}
          onClose={() => setConfirmStop(false)}
        />
      )}
    </>
  );
}
