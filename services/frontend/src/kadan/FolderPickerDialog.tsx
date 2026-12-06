import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, Folder, HardDrive, Monitor } from "lucide-react";
import {
  browseWorkFilesystem,
  type FilesystemBrowseResponse,
  type WorkMachine,
} from "./work";
import ProblemMessage from "./ProblemMessage";
import Dialog from "./Dialog";
import { folderBasename, folderCrumbs } from "./computers";

interface Props {
  machineId?: string | null;
  machineName?: string | null;
  machines?: WorkMachine[];
  onSelect: (path: string, machineId?: string) => void;
  onClose: () => void;
}

export default function FolderPickerDialog({
  machineId,
  machineName,
  machines,
  onSelect,
  onClose,
}: Props) {
  const onlineMachines = useMemo(
    () => (machines ?? []).filter((m) => m.online),
    [machines],
  );
  const [selectedMachineId, setSelectedMachineId] = useState<string>(
    () => machineId ?? onlineMachines[0]?.id ?? "",
  );
  const [browser, setBrowser] = useState<FilesystemBrowseResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>("");
  /** The folder clicked in the list; empty means the folder that is open. */
  const [selectedPath, setSelectedPath] = useState("");

  const activeMachineId = selectedMachineId || machineId || undefined;
  const activeMachine =
    onlineMachines.find((m) => m.id === activeMachineId) ??
    (machines ?? []).find((m) => m.id === activeMachineId) ??
    null;
  const activeMachineName = activeMachine?.display_name ?? machineName ?? null;
  const showComputerPicker = !machineId && onlineMachines.length > 1;

  const lastLoad = useRef<[string | undefined, string | undefined]>([undefined, undefined]);
  const load = useCallback(
    async (path?: string, targetMachineId?: string) => {
      lastLoad.current = [path, targetMachineId];
      setLoading(true);
      setSelectedPath("");
      try {
        const next = await browseWorkFilesystem(path, targetMachineId ?? activeMachineId);
        setBrowser(next);
        setError("");
      } catch (err) {
        setBrowser(null);
        setError(err);
      } finally {
        setLoading(false);
      }
    },
    [activeMachineId],
  );

  useEffect(() => {
    void load(undefined, activeMachineId);
  }, [activeMachineId, load]);

  const currentPath = browser?.current_path ?? "";
  const roots = browser?.roots ?? [];
  const crumbs = folderCrumbs(currentPath);
  const chosenPath = selectedPath || currentPath;
  const chosenName = chosenPath ? folderBasename(chosenPath) : "";

  return (
    <Dialog
      title={activeMachineName ? `Choose folder on ${activeMachineName}` : "Choose folder"}
      onClose={onClose}
      size="large"
      className="folder-picker-dialog"
    >
      <div className="folder-picker-body">

        {showComputerPicker && (
          <div className="work-folder-computers" role="group" aria-label="Choose computer">
            {onlineMachines.map((machine) => (
              <button
                key={machine.id}
                type="button"
                className={`work-root-chip ${machine.id === activeMachineId ? "is-active" : ""}`}
                aria-pressed={machine.id === activeMachineId}
                disabled={loading}
                onClick={() => setSelectedMachineId(machine.id)}
              >
                <Monitor size={13} aria-hidden="true" />
                <span>{machine.display_name}</span>
              </button>
            ))}
          </div>
        )}

        {roots.length > 0 && (
          <div className="work-folder-roots" aria-label="Go to a location">
            {roots.map((root) => (
              <button
                key={root.path}
                type="button"
                className={`work-root-chip ${currentPath === root.path ? "is-active" : ""}`}
                disabled={loading}
                onClick={() => void load(root.path, activeMachineId)}
              >
                <HardDrive size={12} aria-hidden="true" />
                <span>{root.name}</span>
              </button>
            ))}
          </div>
        )}

        <nav className="folder-picker-crumbs" aria-label="Folder location">
          {crumbs.length === 0 ? (
            loading && <span className="field-hint">Loading folders…</span>
          ) : (
            crumbs.map((crumb, index) => {
              const last = index === crumbs.length - 1;
              const name = crumb.name ?? activeMachineName ?? "This computer";
              return (
                <span key={crumb.path} className="folder-picker-crumb">
                  {index > 0 && <ChevronRight size={12} aria-hidden="true" />}
                  {last ? (
                    <strong aria-current="location">{name}</strong>
                  ) : (
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => void load(crumb.path, activeMachineId)}
                    >
                      {name}
                    </button>
                  )}
                </span>
              );
            })
          )}
        </nav>

        <ProblemMessage
          error={error}
          about={{ item: "folder" }}
          retrying={loading}
          onRetry={() => void load(...lastLoad.current)}
        />

        <ul className="work-folder-list" aria-label="Folders">
          {(browser?.entries ?? []).length === 0 && !loading ? (
            error ? null : <li className="panel-hint work-empty-hint">No folders inside</li>
          ) : (
            (browser?.entries ?? []).map((entry) => {
              const selected = entry.path === selectedPath;
              return (
                <li key={entry.path} className={`work-folder-entry-row ${selected ? "selected" : ""}`}>
                  <button
                    type="button"
                    className="work-folder-entry"
                    aria-pressed={selected}
                    onClick={() => setSelectedPath(selected ? "" : entry.path)}
                    onDoubleClick={() => void load(entry.path, activeMachineId)}
                  >
                    <Folder size={14} aria-hidden="true" />
                    <span className="work-folder-entry-name">{entry.name}</span>
                  </button>
                  <button
                    type="button"
                    className="icon work-folder-open"
                    aria-label={`Open ${entry.name}`}
                    title="Open"
                    disabled={loading}
                    onClick={() => void load(entry.path, activeMachineId)}
                  >
                    <ChevronRight size={14} />
                  </button>
                </li>
              );
            })
          )}
        </ul>

        <div className="form-actions">
          <button type="button" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className="primary"
            aria-label={chosenName ? `Use ${chosenName}` : undefined}
            disabled={!chosenPath || loading}
            onClick={() => {
              if (chosenPath) onSelect(chosenPath, activeMachineId);
            }}
          >
            Use this folder
          </button>
        </div>
      </div>
    </Dialog>
  );
}
