import { useCallback, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  Folder,
  FolderPlus,
  Laptop,
  Monitor,
  MoreHorizontal,
  Pencil,
  Trash2,
  Unlink,
  X,
} from "lucide-react";
import ConfirmDialog from "./ConfirmDialog";
import ProblemMessage from "./ProblemMessage";
import { Button, EmptyState, StatusPill } from "./ui";
import ProviderIcon from "./ProviderIcon";
import { usePopover } from "./popover";
import { codingToolsSummary } from "./computers";
import type { DesktopWorkComputer } from "./desktop";
import {
  formatMachineOs,
  harnessMachineStatus,
  type WorkMachine,
  type WorkProject,
} from "./work";

interface Props {
  machines: WorkMachine[];
  projects: WorkProject[];
  desktopComputer: DesktopWorkComputer | null;
  busy: boolean;
  onRenameMachine: (machine: WorkMachine, displayName: string) => Promise<void>;
  onRevokeMachine: (machine: WorkMachine) => Promise<void>;
  onDeleteMachine: (machine: WorkMachine) => Promise<void>;
  onAddFolderForMachine: (machine: WorkMachine) => Promise<void>;
  /** Adds a folder when it does not belong to a listed computer. */
  onAddFolder: () => Promise<void>;
  onDeleteProject: (project: WorkProject) => Promise<void>;
  onToggleBackground: (enabled: boolean) => Promise<void>;
  /** Opens "Where should Kadan run?" so a disconnected computer can sign in again. */
  onSignInAgain?: () => void;
}

/** Asks before a folder and its saved tasks are removed from Kadan. Shared with Settings. */
export function RemoveFolderDialog({ project, onConfirm, onClose }: {
  project: WorkProject;
  onConfirm: () => Promise<void>;
  onClose: () => void;
}) {
  return (
    <ConfirmDialog
      title={`Remove "${project.title}"?`}
      message="Its tasks are deleted from Kadan, and the folder and its files stay on the computer. This can't be undone."
      confirm="Remove"
      onConfirm={onConfirm}
      onClose={onClose}
    />
  );
}

/** Folders listed by name, each with where it lives on its computer. */
export function FolderList({ projects, busy, onRemove }: {
  projects: WorkProject[];
  busy: boolean;
  onRemove: (project: WorkProject) => void;
}) {
  if (projects.length === 0) return <p className="field-hint">No folders yet</p>;
  return (
    <ul className="computer-project-list">
      {projects.map((project) => (
        <li key={project.id} className="computer-project-item">
          <div className="settings-project-info">
            <Folder size={14} aria-hidden="true" />
            <div className="settings-project-text">
              <strong>{project.title}</strong>
              <code className="folder-path" title={project.root_path}>{project.root_path}</code>
            </div>
          </div>
          <button
            type="button"
            className="icon"
            aria-label={`Remove ${project.title}`}
            title="Remove folder"
            disabled={busy}
            onClick={() => onRemove(project)}
          >
            <X size={14} />
          </button>
        </li>
      ))}
    </ul>
  );
}

/** The "…" menu on a computer row: Rename, Disconnect (connected computers), Remove (offline computers). */
export function ComputerMenu({ machine, busy, onRename, onDisconnect, onRemove }: {
  machine: WorkMachine;
  busy: boolean;
  onRename: () => void;
  onDisconnect: () => void;
  onRemove: () => void;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setOpen(false), []);
  usePopover(open, close, rootRef, 140);
  const run = (action: () => void) => () => {
    setOpen(false);
    action();
  };

  return (
    <div className="computer-menu" ref={rootRef}>
      <button
        type="button"
        className="icon"
        aria-label={`More options for ${machine.display_name}`} title={`More options for ${machine.display_name}`}
        aria-haspopup="menu"
        aria-expanded={open}
        disabled={busy}
        onClick={() => setOpen((value) => !value)}
      >
        <MoreHorizontal size={16} />
      </button>
      {open && (
        <div className="menu" role="menu">
          <button type="button" role="menuitem" onClick={run(onRename)}>
            <Pencil size={14} />
            <span className="menu-text">Rename</span>
          </button>
          {machine.role === "remote" && (
            <button type="button" role="menuitem" onClick={run(onDisconnect)}>
              <Unlink size={14} />
              <span className="menu-text">Disconnect</span>
            </button>
          )}
          {!machine.online && (
            <button type="button" role="menuitem" className="danger" onClick={run(onRemove)}>
              <Trash2 size={14} />
              <span className="menu-text">Remove</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}

/** One computer: name and status up front; kind, system, coding tools and folder locations under the details line. */
export function ComputerCard({
  machine,
  projects,
  isThisComputer,
  desktopComputer,
  busy,
  onRename,
  onDisconnect,
  onRemove,
  onAddFolder,
  onRemoveFolder,
  onToggleBackground,
}: {
  machine: WorkMachine;
  projects: WorkProject[];
  isThisComputer: boolean;
  desktopComputer: DesktopWorkComputer | null;
  busy: boolean;
  onRename: (displayName: string) => Promise<void>;
  onDisconnect: () => void;
  onRemove: () => void;
  onAddFolder: () => void;
  onRemoveFolder: (project: WorkProject) => void;
  onToggleBackground: (enabled: boolean) => Promise<void>;
}) {
  const [expanded, setExpanded] = useState(false);
  const [renaming, setRenaming] = useState(false);
  const [renameDraft, setRenameDraft] = useState("");
  const showBackgroundToggle = isThisComputer && desktopComputer?.role === "remote";
  const detailsId = `computer-details-${machine.id}`;

  async function submitRename() {
    const trimmed = renameDraft.trim();
    if (trimmed && trimmed !== machine.display_name) await onRename(trimmed);
    setRenaming(false);
  }

  return (
    <li className="settings-list-item computer-card">
      <div className="settings-row computer-card-head">
        <div className="settings-row-main computer-card-identity">
          {machine.role === "host" ? (
            <Monitor size={17} aria-hidden="true" />
          ) : (
            <Laptop size={17} aria-hidden="true" />
          )}
          {renaming ? (
            <form
              className="computer-rename-form"
              onSubmit={(e) => {
                e.preventDefault();
                void submitRename();
              }}
            >
              <input
                type="text"
                value={renameDraft}
                aria-label="Computer name"
                autoFocus
                maxLength={120}
                disabled={busy}
                onChange={(e) => setRenameDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") setRenaming(false);
                }}
              />
              <button
                type="submit"
                className="icon"
                aria-label="Save name" title="Save name"
                disabled={busy || !renameDraft.trim()}
              >
                <Check size={14} />
              </button>
              <button
                type="button"
                className="icon"
                aria-label="Cancel" title="Cancel"
                disabled={busy}
                onClick={() => setRenaming(false)}
              >
                <X size={14} />
              </button>
            </form>
          ) : (
            <>
              <strong>{machine.display_name}</strong>
              <StatusPill tone={machine.online ? "ok" : "muted"}>
                {machine.online ? "Online" : "Offline"}
              </StatusPill>
              {isThisComputer && <StatusPill>This computer</StatusPill>}
            </>
          )}
        </div>
        {!renaming && (
          <div className="settings-row-actions">
            <ComputerMenu
              machine={machine}
              busy={busy}
              onRename={() => {
                setRenameDraft(machine.display_name);
                setRenaming(true);
              }}
              onDisconnect={onDisconnect}
              onRemove={onRemove}
            />
          </div>
        )}
      </div>

      <button
        type="button"
        className="computer-details-toggle"
        aria-expanded={expanded}
        aria-controls={detailsId}
        onClick={() => setExpanded((value) => !value)}
      >
        <span>{codingToolsSummary(machine.harnesses)}</span>
        <ChevronDown size={13} aria-hidden="true" className={expanded ? "is-open" : ""} />
      </button>

      {expanded && (
        <div className="computer-details" id={detailsId}>
          <p className="field-hint">
            {machine.role === "host" ? "Runs Kadan" : "Connected"} · {formatMachineOs(machine.os)}
          </p>
          {machine.harnesses.length === 0 ? (
            <p className="field-hint">No coding tools found</p>
          ) : (
            <ul className="computer-harnesses" aria-label="Coding tools">
              {machine.harnesses.map((harness) => {
                const st = harnessMachineStatus(harness);
                return (
                  <li key={harness.id} className={`computer-harness-row is-${st.tone}`}>
                    <ProviderIcon harness={harness.id} size={13} />
                    <span>{harness.display_name}</span>
                    <span className="computer-harness-state">{st.label}</span>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}

      <div className="computer-projects">
        <FolderList
          projects={projects}
          busy={busy}
          onRemove={onRemoveFolder}
        />
        {machine.online && (
          <button
            type="button"
            className="button computer-add-folder"
            disabled={busy}
            onClick={onAddFolder}
          >
            <FolderPlus size={13} />
            Add folder
          </button>
        )}
      </div>

      {showBackgroundToggle && (
        <label className="computer-background-toggle">
          <input
            type="checkbox"
            checked={desktopComputer.keep_available_in_background}
            disabled={busy}
            onChange={(e) => void onToggleBackground(e.target.checked)}
          />
          <span className="computer-background-text">
            <strong>Keep this computer available when the window is closed</strong>
            <span className="field-hint">
              You can still start tasks on this computer from another device.
            </span>
          </span>
        </label>
      )}
    </li>
  );
}

export default function ComputersSettings({
  machines,
  projects,
  desktopComputer,
  busy,
  onRenameMachine,
  onRevokeMachine,
  onDeleteMachine,
  onAddFolderForMachine,
  onAddFolder,
  onDeleteProject,
  onToggleBackground,
  onSignInAgain,
}: Props) {
  const [confirmRemove, setConfirmRemove] = useState<WorkMachine | null>(null);
  const [confirmRevoke, setConfirmRevoke] = useState<WorkMachine | null>(null);
  const [confirmRemoveFolder, setConfirmRemoveFolder] = useState<WorkProject | null>(null);

  const sortedMachines = useMemo(
    () =>
      [...machines].sort((a, b) => {
        if (a.role !== b.role) return a.role === "host" ? -1 : 1;
        if (a.online !== b.online) return a.online ? -1 : 1;
        return a.display_name.localeCompare(b.display_name);
      }),
    [machines],
  );

  const { projectsByMachine, otherProjects } = useMemo(() => {
    const known = new Set(machines.map((machine) => machine.id));
    const map = new Map<string, WorkProject[]>();
    const other: WorkProject[] = [];
    for (const project of projects) {
      if (!project.machine_id || !known.has(project.machine_id)) {
        other.push(project);
        continue;
      }
      const list = map.get(project.machine_id) ?? [];
      list.push(project);
      map.set(project.machine_id, list);
    }
    return { projectsByMachine: map, otherProjects: other };
  }, [machines, projects]);

  const noComputers = sortedMachines.length === 0;

  return (
    <section className="page-card settings-card" aria-labelledby="computers-title">
      <header className="settings-section-head">
        <div>
          <h2 id="computers-title">Computers</h2>
          <p className="field-hint">Start tasks in folders on any online computer.</p>
        </div>
      </header>

      {desktopComputer?.auth_revoked && (
        <ProblemMessage
          error="This computer was disconnected."
          actions={onSignInAgain && <Button onClick={onSignInAgain}>Sign in again</Button>}
        />
      )}

      {noComputers && otherProjects.length === 0 ? (
        <EmptyState
          action={
            <Button disabled={busy} onClick={() => void onAddFolder()}>
              <FolderPlus size={13} />
              Add folder
            </Button>
          }
        >
          No computers yet. Open Kadan on a computer to add it.
        </EmptyState>
      ) : (
        <ul className="settings-list computers-list">
          {sortedMachines.map((machine) => (
            <ComputerCard
              key={machine.id}
              machine={machine}
              projects={projectsByMachine.get(machine.id) ?? []}
              isThisComputer={desktopComputer?.machine_id === machine.id}
              desktopComputer={desktopComputer}
              busy={busy}
              onRename={(name) => onRenameMachine(machine, name)}
              onDisconnect={() => setConfirmRevoke(machine)}
              onRemove={() => setConfirmRemove(machine)}
              onAddFolder={() => void onAddFolderForMachine(machine)}
              onRemoveFolder={setConfirmRemoveFolder}
              onToggleBackground={onToggleBackground}
            />
          ))}
          {(noComputers || otherProjects.length > 0) && (
            <li className="settings-list-item computer-card">
              <div className="settings-row computer-card-head">
                <div className="settings-row-main computer-card-identity">
                  <Folder size={17} aria-hidden="true" />
                  <strong>{noComputers ? "Folders" : "Other folders"}</strong>
                </div>
              </div>
              <div className="computer-projects">
                <FolderList
                  projects={otherProjects}
                  busy={busy}
                  onRemove={setConfirmRemoveFolder}
                />
                {noComputers && (
                  <button
                    type="button"
                    className="button computer-add-folder"
                    disabled={busy}
                    onClick={() => void onAddFolder()}
                  >
                    <FolderPlus size={13} />
                    Add folder
                  </button>
                )}
              </div>
            </li>
          )}
        </ul>
      )}

      {confirmRevoke && (
        <ConfirmDialog
          title={`Disconnect "${confirmRevoke.display_name}"?`}
          message="It stays offline until you sign in on it again, and its tasks stay saved."
          confirm="Disconnect"
          onConfirm={() => onRevokeMachine(confirmRevoke)}
          onClose={() => setConfirmRevoke(null)}
        />
      )}

      {confirmRemove && (
        <ConfirmDialog
          title={`Remove "${confirmRemove.display_name}"?`}
          message="Its saved folders and tasks are deleted from Kadan, and files on that computer stay. This can't be undone."
          confirm="Remove"
          onConfirm={() => onDeleteMachine(confirmRemove)}
          onClose={() => setConfirmRemove(null)}
        />
      )}

      {confirmRemoveFolder && (
        <RemoveFolderDialog
          project={confirmRemoveFolder}
          onConfirm={() => onDeleteProject(confirmRemoveFolder)}
          onClose={() => setConfirmRemoveFolder(null)}
        />
      )}
    </section>
  );
}
