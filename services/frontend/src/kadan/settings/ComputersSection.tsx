import { useCallback, useEffect, useState } from "react";
import ComputersSettings from "../ComputersSettings";
import FolderPickerDialog from "../FolderPickerDialog";
import ProblemMessage from "../ProblemMessage";
import ServerSettings from "../ServerSettings";
import { retryable } from "../problem";
import {
  canManageConnections,
  getDesktopLocalAgent,
  getDesktopWorkComputer,
  isMobileApp,
  pickDesktopFolder,
  updateDesktopLocalAgent,
  updateDesktopWorkComputer,
  type DesktopLocalAgentStatus,
  type DesktopWorkComputer,
} from "../desktop";
import { listNetworkAgents, type NetworkAgentPublic } from "../networkAgents";
import {
  createWorkProject,
  deleteWorkMachine,
  deleteWorkProject,
  listWorkMachines,
  listWorkProjects,
  revokeWorkMachine,
  updateWorkMachine,
  type WorkMachine,
  type WorkProject,
} from "../work";
import type { SettingsSectionProps } from "./types";

export default function ComputersSection({
  desktopMode,
  desktopHost,
  status,
  onOpenServerSettings,
  onServerConnected,
  onChanged,
}: SettingsSectionProps) {
  const [projects, setProjects] = useState<WorkProject[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [folderDialogOpen, setFolderDialogOpen] = useState(false);
  const [machines, setMachines] = useState<WorkMachine[]>([]);
  const [desktopComputer, setDesktopComputer] = useState<DesktopWorkComputer | null>(null);
  const [folderDialogMachine, setFolderDialogMachine] = useState<{
    id?: string;
    name?: string;
  }>({});
  /** The list has loaded once; until then a failed load shows only the problem, never "No computers yet". */
  const [loaded, setLoaded] = useState(false);
  const [localAgent, setLocalAgent] = useState<DesktopLocalAgentStatus | null>(null);
  const [networkAgents, setNetworkAgents] = useState<NetworkAgentPublic[]>([]);
  const [togglingLocalAgent, setTogglingLocalAgent] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [projList, machineList, localComp, localAgentState, netAgentList] = await Promise.all([
        listWorkProjects(),
        listWorkMachines().catch(() => [] as WorkMachine[]),
        desktopMode ? getDesktopWorkComputer() : Promise.resolve(null),
        desktopMode ? getDesktopLocalAgent() : Promise.resolve(null),
        listNetworkAgents(true).catch(() => [] as NetworkAgentPublic[]),
      ]);
      setProjects(projList);
      setMachines(machineList);
      setDesktopComputer(localComp);
      setLocalAgent(localAgentState);
      setNetworkAgents(netAgentList);
      setLoaded(true);
      setError("");
    } catch (err) {
      setError(retryable(err, () => void refresh()));
    }
  }, [desktopMode]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function addFolderPath(path: string, machineId?: string) {
    setBusy(true);
    setError("");
    try {
      await createWorkProject({ root_path: path, machine_id: machineId });
      await refresh();
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void addFolderPath(path, machineId)));
    } finally {
      setBusy(false);
    }
  }

  async function handleAddFolder(targetMachine?: WorkMachine) {
    setError("");
    const isThisDesktop =
      desktopMode &&
      (!targetMachine ||
        !desktopComputer ||
        targetMachine.id === desktopComputer.machine_id);
    if (isThisDesktop) {
      const picked = await pickDesktopFolder();
      if (picked.supported) {
        if (picked.path) {
          await addFolderPath(
            picked.path,
            targetMachine?.id ?? desktopComputer?.machine_id,
          );
        }
        return;
      }
    }
    setFolderDialogMachine({
      id: targetMachine?.id,
      name: targetMachine?.display_name,
    });
    setFolderDialogOpen(true);
  }

  async function handleRenameMachine(machine: WorkMachine, displayName: string) {
    setBusy(true);
    setError("");
    try {
      await updateWorkMachine(machine.id, {
        display_name: displayName,
        expected_version: machine.version,
      });
      await refresh();
      onChanged();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  async function handleRevokeMachine(machine: WorkMachine) {
    setBusy(true);
    setError("");
    try {
      await revokeWorkMachine(machine.id);
      await refresh();
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleRevokeMachine(machine)));
    } finally {
      setBusy(false);
    }
  }

  async function handleDeleteMachine(machine: WorkMachine) {
    setBusy(true);
    setError("");
    try {
      await deleteWorkMachine(machine.id);
      await refresh();
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleDeleteMachine(machine)));
    } finally {
      setBusy(false);
    }
  }

  async function handleToggleBackground(enabled: boolean) {
    setBusy(true);
    setError("");
    try {
      const updated = await updateDesktopWorkComputer({
        keep_available_in_background: enabled,
      });
      setDesktopComputer(updated);
    } catch (err) {
      setError(retryable(err, () => void handleToggleBackground(enabled)));
    } finally {
      setBusy(false);
    }
  }

  async function handleToggleLocalAgent(enabled: boolean) {
    setTogglingLocalAgent(true);
    setError("");
    try {
      const updated = await updateDesktopLocalAgent(enabled);
      setLocalAgent(updated);
      await refresh();
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleToggleLocalAgent(enabled)));
    } finally {
      setTogglingLocalAgent(false);
    }
  }

  async function handleDeleteProject(project: WorkProject) {
    setBusy(true);
    setError("");
    try {
      await deleteWorkProject(project.id, true);
      await refresh();
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleDeleteProject(project)));
    } finally {
      setBusy(false);
    }
  }

  const serverDot = !status
    ? ""
    : status.tsuchi.state !== "ready" || status.hikari.state === "unavailable"
      ? "down"
      : status.hikari.state !== "ready"
        ? "warn"
        : "ready";

  return (
    <>
      <ProblemMessage error={error} onDismiss={loaded ? () => setError("") : undefined} />

      {(desktopMode || (typeof canManageConnections === "function" && canManageConnections())) && (
        <section className="page-card settings-card" aria-labelledby="where-kadan-runs-title">
          <header className="settings-section-head where-kadan-runs-head">
            <h2 id="where-kadan-runs-title">
              {typeof isMobileApp === "function" && isMobileApp() ? "Connected computer" : "Where Kadan runs"}
            </h2>
            <span className="where-kadan-runs-status">
              <span className={`dot ${serverDot}`} aria-hidden="true" />
              <span>
                {typeof isMobileApp === "function" && isMobileApp()
                  ? desktopHost || "Another computer"
                  : !desktopHost || desktopHost === "This computer"
                    ? "This computer"
                    : desktopHost}
              </span>
            </span>
          </header>
          <ServerSettings
            inline
            onConnected={(nextHost) => {
              onServerConnected?.(nextHost);
              void refresh();
              onChanged();
            }}
          />
        </section>
      )}

      {desktopMode && localAgent && (
        <section className="page-card settings-card" aria-labelledby="local-agent-toggle-title">
          <header className="settings-section-head">
            <h2 id="local-agent-toggle-title">Kadan agent on this computer</h2>
          </header>
          <label className="settings-switch-row">
            <div className="settings-setting-text">
              <strong>Run a Kadan agent on this computer</strong>
              <span className="field-hint">
                Uses the AI models downloaded on this computer and shares this agent with your other devices. Turn it off if you don’t want an agent or model downloads here.
              </span>
            </div>
            <input
              type="checkbox"
              checked={localAgent.local_agent_enabled}
              disabled={togglingLocalAgent}
              onChange={(event) => void handleToggleLocalAgent(event.target.checked)}
            />
          </label>
        </section>
      )}

      {networkAgents.filter((a) => a.agent_enabled).length > 1 && (
        <section className="page-card settings-card" aria-labelledby="network-agents-overview-title">
          <header className="settings-section-head">
            <h2 id="network-agents-overview-title">Kadan agents on your network</h2>
          </header>
          <ul className="settings-list">
            {networkAgents
              .filter((a) => a.agent_enabled)
              .map((netAgent) => (
                <li key={netAgent.machine_id} className="settings-list-item">
                  <div className="settings-row">
                    <div className="settings-setting-text">
                      <strong>{netAgent.effective_display_name}</strong>
                      <span className="field-hint">
                        {netAgent.computer_name} · {netAgent.online ? "Online" : "Offline"}
                      </span>
                    </div>
                  </div>
                </li>
              ))}
          </ul>
        </section>
      )}

      {loaded && <ComputersSettings
        machines={machines}
        projects={projects}
        desktopComputer={desktopComputer}
        busy={busy}
        onRenameMachine={handleRenameMachine}
        onRevokeMachine={handleRevokeMachine}
        onDeleteMachine={handleDeleteMachine}
        onAddFolderForMachine={(machine) => handleAddFolder(machine)}
        onAddFolder={() => handleAddFolder()}
        onDeleteProject={handleDeleteProject}
        onToggleBackground={handleToggleBackground}
        onSignInAgain={onOpenServerSettings}
      />}

      {folderDialogOpen && (
        <FolderPickerDialog
          machineId={folderDialogMachine.id}
          machineName={folderDialogMachine.name}
          machines={machines}
          onSelect={(path, targetMachineId) => {
            setFolderDialogOpen(false);
            setFolderDialogMachine({});
            void addFolderPath(path, targetMachineId);
          }}
          onClose={() => {
            setFolderDialogOpen(false);
            setFolderDialogMachine({});
          }}
        />
      )}
    </>
  );
}
