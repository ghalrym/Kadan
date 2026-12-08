import { useEffect, useRef, useState } from "react";
import {
  AlarmClockOff,
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronDown,
  Eye,
  Globe,
  HeartPulse,
  LayoutGrid,
  MoreHorizontal,
  PanelLeftClose,
  Pencil,
  Plus,
  Puzzle,
  Repeat,
  RotateCcw,
  Search,
  Settings,
  Trash2,
  Users,
  X,
  XCircle,
} from "lucide-react";
import type { AgentSettingsView } from "./agentSettings";
import type { GroupChatSummary, NavPreviews } from "./community";
import ConfirmDialog from "./ConfirmDialog";
import { isParticipantActive, type GroupChatDirectChat } from "./groupChat";
import Pet from "./Pet.tsx";
import { NavTile } from "./NavTile";
import { ParticipantAvatar } from "./PetAvatar";
import type { UserProfile } from "./profile";
import {
  formatRegularChatTimestamp,
  formatThreadSourceLabel,
  sortRegularChatsDesc,
  type RegularChatThread,
} from "./regularChat";
import { settingsAttention, type SettingsSectionId } from "./settings/sections";
import { useAgentPet } from "./PetContext";
import {
  formatPlainScheduleSummary,
  formatRoutineNextRun,
  formatRunTimestamp,
  groupRoutinesByBucket,
  isFuzzySchedule,
  isRecurringSchedule,
  matchesRoutineQuery,
  matchesRoutineRunQuery,
  routineRunStatusLabel,
  type RoutineRunSummary,
  type RoutineView,
} from "./routines";
import { aroundLabel, backInLabel, failedRunsLabel } from "./sidebarLabels";
import type { DesktopServerState } from "./desktop";
import NetworkAgentPet from "./NetworkAgentPet";
import type { NetworkAgentPublic } from "./networkAgents";
import SidebarPetStage from "./SidebarPetStage";
import type { Agent, Status } from "./types";
import { Button } from "./ui";
import ProblemMessage from "./ProblemMessage";
import {
  groupThreadsByBucket,
  isThreadActive,
  listWorkProjects,
  matchesThreadQuery,
  pendingRequestsFor,
  snoozeRemaining,
  workStatusLabel,
  type WorkProject,
  type WorkThread,
} from "./work";

export type SidebarMode = "agents" | "chats" | "threads" | "routines";

export type Page =
  | { name: "chat" }
  | { name: "regular-chat"; threadId?: string | null }
  | { name: "network-chat"; machineId: string }
  | { name: "group-chat"; openDrawer?: boolean }
  | { name: "direct"; participantId: string }
  | { name: "space"; itemId?: string }
  | { name: "sites"; siteId?: string }
  | { name: "plugins" }
  | { name: "settings"; section?: SettingsSectionId; linked?: boolean; returnToGroupChat?: boolean }
  | { name: "work-new"; mode?: "work" | "routine" }
  | { name: "work-thread"; threadId: string }
  | { name: "routine"; routineId: string }
  | { name: "routine-run"; runId: string };

type Shelf = "working" | "snoozed" | "settled";
type Shelves = Record<Shelf, boolean>;

type RoutineShelf = "running" | "settled";
type RoutineShelves = Record<RoutineShelf, boolean>;

const SHELVES_KEY = "kadan:work:shelves";
const ROUTINE_SHELVES_KEY = "kadan:routines:shelves";
const SETTLED_PAGE = 25;
const DEFAULT_SHELVES: Shelves = { working: true, snoozed: false, settled: false };
const DEFAULT_ROUTINE_SHELVES: RoutineShelves = { running: true, settled: false };

function readShelves(): Shelves {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(SHELVES_KEY) : null;
    return raw ? { ...DEFAULT_SHELVES, ...JSON.parse(raw) } : DEFAULT_SHELVES;
  } catch {
    return DEFAULT_SHELVES;
  }
}

function writeShelves(shelves: Shelves): void {
  try {
    localStorage.setItem(SHELVES_KEY, JSON.stringify(shelves));
  } catch {
    // Shelf state is a convenience; ignore storage errors.
  }
}

function readRoutineShelves(): RoutineShelves {
  try {
    const raw =
      typeof localStorage !== "undefined" ? localStorage.getItem(ROUTINE_SHELVES_KEY) : null;
    return raw ? { ...DEFAULT_ROUTINE_SHELVES, ...JSON.parse(raw) } : DEFAULT_ROUTINE_SHELVES;
  } catch {
    return DEFAULT_ROUTINE_SHELVES;
  }
}

function writeRoutineShelves(shelves: RoutineShelves): void {
  try {
    localStorage.setItem(ROUTINE_SHELVES_KEY, JSON.stringify(shelves));
  } catch {
    // Shelf state is a convenience; ignore storage errors.
  }
}

function byUpdatedDesc(a: WorkThread, b: WorkThread): number {
  return (b.updated_at ?? "").localeCompare(a.updated_at ?? "");
}

function bySnoozeAsc(a: WorkThread, b: WorkThread): number {
  return (a.snoozed_until ?? "").localeCompare(b.snoozed_until ?? "");
}

/** Avatars shown on the Group Chat row before the rest are counted. */

/** The "…" menu on a task row, holding the one way to move it between sections. */
function TaskRowMenu({ title, label, icon, onSelect }: {
  title: string;
  label: string;
  icon: React.ReactNode;
  onSelect: () => void;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);
  return (
    <div className="work-row-menu" ref={box}>
      <button
        type="button"
        className="icon work-row-more"
        aria-label={`More options for ${title}`} title={`More options for ${title}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={(event) => {
          event.stopPropagation();
          setOpen(!open);
        }}
      >
        <MoreHorizontal size={15} />
      </button>
      {open && (
        <div className="menu" role="menu">
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setOpen(false);
              onSelect();
            }}
          >
            {icon}
            {label}
          </button>
        </div>
      )}
    </div>
  );
}

/** The "…" menu on a Regular Chat row, offering Rename and Delete. */
function ChatRowMenu({
  title,
  onRename,
  onDelete,
}: {
  title: string;
  onRename: () => void;
  onDelete: () => void;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);
  return (
    <div className="work-row-menu" ref={box}>
      <button
        type="button"
        className="icon work-row-more"
        aria-label={`More options for ${title}`}
        title={`More options for ${title}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={(event) => {
          event.stopPropagation();
          setOpen(!open);
        }}
      >
        <MoreHorizontal size={15} />
      </button>
      {open && (
        <div className="menu" role="menu">
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setOpen(false);
              onRename();
            }}
          >
            <Pencil size={14} aria-hidden="true" />
            Rename
          </button>
          <button
            type="button"
            role="menuitem"
            className="danger"
            onClick={() => {
              setOpen(false);
              onDelete();
            }}
          >
            <Trash2 size={14} aria-hidden="true" />
            Delete
          </button>
        </div>
      )}
    </div>
  );
}

interface Props {
  agent: Agent | null;
  profile: UserProfile;
  onProfile: () => void;
  groupChat: GroupChatSummary | null;
  groupChatUnread: boolean;
  chatUnread: boolean;
  navPreviews: NavPreviews;
  directChats: GroupChatDirectChat[];
  directUnread: Set<string>;
  onOpenDirect: (participantId: string) => void;
  page: Page;
  status: Status | null;
  closeRef: React.RefObject<HTMLButtonElement | null>;
  onClose: () => void;
  /** Opens Settings at a section, from the attention line under the Settings button. */
  onOpenSettings: (section: SettingsSectionId, view?: AgentSettingsView) => void;
  /** Reloads Kadan's status and the agent after Kadan could not be reached. */
  onRetry: () => void;
  onPage: (page: Page["name"]) => void;
  desktopHost?: string;
  onServerSettings?: () => void;
  workThreads?: WorkThread[];
  /** False until the task list has loaded once; the list then shows only `tasksProblem`, never "No tasks yet". */
  tasksLoaded?: boolean;
  tasksProblem?: unknown;
  workMachinesCount?: number;
  onOpenWorkThread?: (threadId: string) => void;
  onNewWorkThread?: (initialMode?: "work" | "routine") => void;
  onSettleWorkThread?: (threadId: string) => void;
  onUnsettleWorkThread?: (threadId: string) => void;
  onWakeWorkThread?: (threadId: string) => void;
  sidebarMode?: SidebarMode;
  onSidebarModeChange?: (mode: SidebarMode) => void;
  routines?: RoutineView[];
  /** False until routines have loaded once; the list then shows only `routinesProblem`, never "No routines yet". */
  routinesLoaded?: boolean;
  routinesProblem?: unknown;
  routineHostTimezone?: string | null;
  runningRoutineRuns?: RoutineRunSummary[];
  settledRoutineRuns?: RoutineRunSummary[];
  settledRoutineRunsTotal?: number;
  settledRoutineRunsHasMore?: boolean;
  loadingMoreSettledRuns?: boolean;
  unreadFailedRoutineRuns?: number;
  heartbeatPulsing?: boolean;
  onOpenRoutine?: (routineId: string) => void;
  onOpenRoutineRun?: (runId: string) => void;
  onLoadMoreSettledRuns?: () => void;
  regularChats?: RegularChatThread[];
  /** False until chats have loaded once; the list then shows only `regularChatsProblem`, never "No chats yet". */
  regularChatsLoaded?: boolean;
  regularChatsLoading?: boolean;
  regularChatsHasMore?: boolean;
  loadingMoreRegularChats?: boolean;
  regularChatsProblem?: unknown;
  regularChatQuery?: string;
  onRegularChatQueryChange?: (query: string) => void;
  onOpenRegularChat?: (threadId: string) => void;
  onNewRegularChat?: () => void;
  onRenameRegularChat?: (thread: RegularChatThread, nextTitle: string) => Promise<void> | void;
  onDeleteRegularChat?: (thread: RegularChatThread) => Promise<void> | void;
  onLoadMoreRegularChats?: () => void;
  serverConnection?: {
    state: DesktopServerState;
    localAgentEnabled?: boolean;
    localAgentReady?: boolean;
    retry: () => void;
    openSignIn: () => void;
  };
  rememberedAgentName?: string;
  networkAgents?: NetworkAgentPublic[];
  activeMachineId?: string | null;
  thisMachineId?: string;
  localAgentEnabled?: boolean;
  onOpenNetworkAgent?: (machineId: string) => void;
  /** Live busy state and pet-editor trigger for the docked Pet Stage. */
  busy?: boolean;
  onEditPet?: () => void;
  /** Desktop collapse action so agent-first users can hide the sidebar. */
  onCollapse?: () => void;
}

export default function Sidebar(props: Props) {
  const { agent, page, status } = props;
  const sheet = useAgentPet(agent?.key ?? "");
  const key = agent?.key ?? "";
  const serverDisconnected = Boolean(
    props.serverConnection && props.serverConnection.state !== "connected",
  );
  const { plugins } = props.navPreviews;
  const sites = props.navPreviews.sites ?? [];
  const pluginTrouble = plugins.some((server) => server.enabled && server.status === "error");
  // Until Group Chat answers, the agent is the only other member worth showing.
  const groupMembers = props.groupChat
    ? props.groupChat.participants.filter(isParticipantActive)
    : key ? [{ kind: "kadan_agent" as const, agent_key: key, handle: key, pet: null }] : [];
  const [query, setQuery] = useState("");
  const [shelves, setShelves] = useState<Shelves>(() => readShelves());
  const [settledLimit, setSettledLimit] = useState(SETTLED_PAGE);
  const [projects, setProjects] = useState<WorkProject[]>([]);
  const [localMode, setLocalMode] = useState<SidebarMode>("threads");
  const [routineShelves, setRoutineShelves] = useState<RoutineShelves>(() => readRoutineShelves());
  const [renamingChatId, setRenamingChatId] = useState<string | null>(null);
  const [renameChatDraft, setRenameChatDraft] = useState("");
  const [renameChatBusy, setRenameChatBusy] = useState(false);
  const [renameChatError, setRenameChatError] = useState<unknown>("");
  const [deletingChat, setDeletingChat] = useState<RegularChatThread | null>(null);

  const activeMode: SidebarMode = props.sidebarMode ?? localMode;
  const workThreads = props.workThreads ?? [];
  const regularChats = sortRegularChatsDesc(props.regularChats ?? []);
  const routines = props.routines ?? [];
  const runningRoutineRuns = props.runningRoutineRuns ?? [];
  const settledRoutineRuns = props.settledRoutineRuns ?? [];
  const unreadFailedCount = props.unreadFailedRoutineRuns ?? 0;
  const chatQuery = props.regularChatQuery ?? query;
  const searchingChats = chatQuery.trim().length > 0;

  // Project names and badges are shown on each thread row; reload when a thread
  // points at a project we have not seen yet.
  const unknownProject = workThreads.some((t) => !projects.some((p) => p.id === t.project_id));
  useEffect(() => {
    if (!unknownProject) return;
    let cancelled = false;
    void listWorkProjects()
      .then((list) => {
        if (!cancelled) setProjects(list);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [key, unknownProject, workThreads.length]);

  const projectById = new Map(projects.map((p) => [p.id, p]));
  const distinctMachineIds = new Set<string>();
  for (const t of workThreads) {
    if (t.machine_id) distinctMachineIds.add(t.machine_id);
  }
  for (const p of projects) {
    if (p.machine_id) distinctMachineIds.add(p.machine_id);
  }
  const multiComputer = (props.workMachinesCount ?? 0) >= 2 || distinctMachineIds.size >= 2;
  const searching = query.trim().length > 0;
  const visible = workThreads.filter((t) => {
    const project = projectById.get(t.project_id);
    return matchesThreadQuery(
      t,
      query,
      project?.title ?? "",
      t.machine_name ?? project?.machine_name ?? "",
    );
  });
  const buckets = groupThreadsByBucket(visible);
  buckets.default.sort(byUpdatedDesc);
  buckets.working.sort(byUpdatedDesc);
  buckets.snoozed.sort(bySnoozeAsc);
  buckets.settled.sort(byUpdatedDesc);
  const isOpen = (shelf: Shelf) => shelves[shelf] || (searching && buckets[shelf].length > 0);

  const visibleRoutines = routines.filter((r) => matchesRoutineQuery(r, query));
  const groupedRoutines = groupRoutinesByBucket(visibleRoutines);
  const visibleRunningRuns = runningRoutineRuns.filter((run) => matchesRoutineRunQuery(run, query));
  const visibleSettledRuns = settledRoutineRuns.filter((run) => matchesRoutineRunQuery(run, query));
  const settledRunsCount = searching
    ? visibleSettledRuns.length
    : Math.max(props.settledRoutineRunsTotal ?? 0, visibleSettledRuns.length);
  const isRoutineShelfOpen = (shelf: RoutineShelf) => {
    const items = shelf === "running" ? visibleRunningRuns : visibleSettledRuns;
    return routineShelves[shelf] || (searching && items.length > 0);
  };

  /** How many tasks need the person (or are working), shown on the pill's Tasks half. */
  function tasksBadge() {
    if (needsYouCount > 0) {
      const label = `${needsYouCount} ${needsYouCount === 1 ? "needs" : "need"} you`;
      return <span className="mode-badge needs-you" role="status" aria-label={label} title={label}>{needsYouCount}</span>;
    }
    if (workingCount > 0) {
      const label = `${workingCount} working`;
      return <span className="mode-badge" role="status" aria-label={label} title={label}>{workingCount}</span>;
    }
    return null;
  }

  function selectMode(next: SidebarMode) {
    setLocalMode(next);
    props.onSidebarModeChange?.(next);
  }

  function toggleShelf(shelf: Shelf) {
    setShelves((prev) => {
      const next = { ...prev, [shelf]: !prev[shelf] };
      writeShelves(next);
      return next;
    });
  }

  function toggleRoutineShelf(shelf: RoutineShelf) {
    setRoutineShelves((prev) => {
      const next = { ...prev, [shelf]: !prev[shelf] };
      writeRoutineShelves(next);
      return next;
    });
  }

  const fullAttention =
    props.localAgentEnabled === false && (!props.networkAgents || props.networkAgents.length === 0)
      ? null
      : settingsAttention(status);
  // The agent chat already shows the same setup step with its own button, so the sidebar
  // stays quiet there instead of offering a second one.
  const attention = page.name === "chat" && fullAttention && !fullAttention.retry ? null : fullAttention;

  const workingCount = workThreads.filter(
    (thread) =>
      (isThreadActive(thread.run_status) && thread.run_status !== "waiting") ||
      (thread.active_subagent_count ?? 0) > 0,
  ).length;
  // Matches the "Needs you" group, plus any task elsewhere that is paused waiting on an answer.
  const defaultBucketIds = new Set(groupThreadsByBucket(workThreads).default.map((thread) => thread.id));
  const needsYouCount = workThreads.filter(
    (thread) => pendingRequestsFor(thread).length > 0 || defaultBucketIds.has(thread.id),
  ).length;
  const selectedWorkId = page.name === "work-thread" ? page.threadId : null;
  const selectedRegularChatId = page.name === "regular-chat" ? (page.threadId ?? null) : null;
  const selectedRoutineId = page.name === "routine" ? page.routineId : null;
  const selectedRoutineRunId = page.name === "routine-run" ? page.runId : null;

  /** A task's status as one crisp shape+color mark; its words are the tooltip and what screen readers say. */
  function renderStatus(thread: WorkThread) {
    const mark = (tone: string, label: string, glyph: React.ReactNode) => (
      <span className={`work-row-status ${tone}`} role="img" aria-label={label} title={label}>
        {glyph}
      </span>
    );
    if (pendingRequestsFor(thread).length > 0) {
      return mark("is-warn", workStatusLabel("waiting"), <AlertCircle size={14} strokeWidth={2.1} aria-hidden="true" />);
    }
    if (isThreadActive(thread.run_status) || (thread.active_subagent_count ?? 0) > 0) {
      const label =
        !isThreadActive(thread.run_status) && (thread.active_subagent_count ?? 0) > 0
          ? `${thread.active_subagent_count} ${thread.active_subagent_count === 1 ? "helper" : "helpers"} working`
          : workStatusLabel(thread.run_status);
      return mark("is-active", label, <span className="work-step-spinner small" aria-hidden="true" />);
    }
    if (thread.bucket === "snoozed") {
      return <span className="work-row-status">{backInLabel(snoozeRemaining(thread.snoozed_until))}</span>;
    }
    if (thread.run_status === "failed") {
      return mark("is-error", workStatusLabel("failed"), <XCircle size={14} strokeWidth={2.1} aria-hidden="true" />);
    }
    const review = thread.run_status === "idle" || thread.run_status === "completed";
    if (review) {
      const done = thread.bucket === "settled";
      return mark(
        "is-review",
        workStatusLabel(thread.run_status),
        done
          ? <CheckCircle2 size={14} strokeWidth={2.1} aria-hidden="true" />
          : <Eye size={14} strokeWidth={2.1} aria-hidden="true" />,
      );
    }
    return mark("", workStatusLabel(thread.run_status), <span className="work-row-dot" aria-hidden="true" />);
  }

  async function submitChatRename(thread: RegularChatThread) {
    const trimmed = renameChatDraft.trim();
    if (!trimmed || renameChatBusy) return;
    if (trimmed === thread.title) {
      setRenamingChatId(null);
      setRenameChatError("");
      return;
    }
    setRenameChatBusy(true);
    setRenameChatError("");
    try {
      await props.onRenameRegularChat?.(thread, trimmed);
      setRenamingChatId(null);
    } catch (error) {
      setRenameChatError(error);
    } finally {
      setRenameChatBusy(false);
    }
  }

  function renderRegularChatRow(thread: RegularChatThread) {
    const selected = selectedRegularChatId === thread.id;
    const isRenaming = renamingChatId === thread.id;
    const activityAt = thread.last_message_at ?? thread.updated_at;
    const stamp = formatRegularChatTimestamp(activityAt);
    const sourceLabel = formatThreadSourceLabel(thread.external_source);
    if (isRenaming) {
      return (
        <div
          key={thread.id}
          className={`chat-row work-thread-row regular-chat-row is-renaming ${selected ? "selected" : ""}`}
        >
          <form
            className="regular-chat-row-rename"
            onSubmit={(event) => {
              event.preventDefault();
              void submitChatRename(thread);
            }}
          >
            <input
              type="text"
              aria-label={`Rename ${thread.title}`}
              value={renameChatDraft}
              maxLength={120}
              autoFocus
              disabled={renameChatBusy}
              onChange={(event) => setRenameChatDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Escape") {
                  event.preventDefault();
                  setRenamingChatId(null);
                  setRenameChatError("");
                }
              }}
            />
            <button
              type="submit"
              className="icon"
              aria-label="Save title"
              title="Save title"
              disabled={renameChatBusy || !renameChatDraft.trim()}
            >
              <Check size={14} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="icon"
              aria-label="Cancel rename"
              title="Cancel rename"
              disabled={renameChatBusy}
              onClick={() => {
                setRenamingChatId(null);
                setRenameChatError("");
              }}
            >
              <X size={14} aria-hidden="true" />
            </button>
          </form>
        </div>
      );
    }
    return (
      <div
        key={thread.id}
        className={`chat-row work-thread-row regular-chat-row has-menu ${selected ? "selected" : ""}`}
      >
        <button
          type="button"
          className="chat-row-open"
          aria-current={selected ? "page" : undefined}
          onClick={() => props.onOpenRegularChat?.(thread.id)}
        >
          <span className="work-row-title">{thread.title}</span>
          <span className="work-row-meta regular-chat-row-meta">
            {stamp && (
              <time className="work-row-time" dateTime={activityAt}>
                {stamp}
              </time>
            )}
            {sourceLabel && <span className="regular-chat-row-source">{sourceLabel}</span>}
          </span>
        </button>
        <ChatRowMenu
          title={thread.title}
          onRename={() => {
            setRenamingChatId(thread.id);
            setRenameChatDraft(thread.title);
            setRenameChatError("");
          }}
          onDelete={() => setDeletingChat(thread)}
        />
      </div>
    );
  }

  function renderThreadRow(thread: WorkThread) {
    const selected = selectedWorkId === thread.id;
    const project = projectById.get(thread.project_id);
    const projectTitle = project?.title ?? "Folder";
    const computerName = thread.machine_name ?? project?.machine_name ?? null;
    const computerOffline = Boolean(
      thread.machine_id &&
        (thread.machine_online === false ||
          (thread.machine_online === undefined && project?.machine_online === false)),
    );
    let menu: React.ReactNode = null;
    if (thread.bucket === "snoozed") {
      menu = (
        <TaskRowMenu
          title={thread.title}
          label="Bring back now"
          icon={<AlarmClockOff size={14} />}
          onSelect={() => props.onWakeWorkThread?.(thread.id)}
        />
      );
    } else if (thread.bucket === "settled") {
      menu = (
        <TaskRowMenu
          title={thread.title}
          label="Reopen"
          icon={<RotateCcw size={14} />}
          onSelect={() => props.onUnsettleWorkThread?.(thread.id)}
        />
      );
    } else if (props.onSettleWorkThread && thread.bucket === "default") {
      menu = (
        <TaskRowMenu
          title={thread.title}
          label="Mark done"
          icon={<CheckCircle2 size={14} />}
          onSelect={() => props.onSettleWorkThread?.(thread.id)}
        />
      );
    }
    return (
      <div
        key={thread.id}
        className={`chat-row work-thread-row ${menu ? "has-menu" : ""} ${selected ? "selected" : ""}`}
      >
        <button
          className="chat-row-open"
          aria-current={selected ? "page" : undefined}
          onClick={() => props.onOpenWorkThread?.(thread.id)}
        >
          <span className="work-row-title">{thread.title}</span>
          <span className="work-row-meta">
            {renderStatus(thread)}
            <span className="work-row-project">
              {multiComputer && computerName ? `${projectTitle} · ${computerName}` : projectTitle}
            </span>
            {multiComputer && computerOffline && (
              <span
                className="work-machine-dot is-offline"
                title={`${computerName ?? "Computer"} is offline.`}
                aria-label={`${computerName ?? "Computer"} is offline.`}
              />
            )}
          </span>
        </button>
        {menu}
      </div>
    );
  }

  function renderRoutineRow(routine: RoutineView) {
    const selected = selectedRoutineId === routine.id;
    const recurring = isRecurringSchedule(routine.schedule);
    const fuzzy = isFuzzySchedule(routine.schedule);
    const nextLabel = formatRoutineNextRun(routine, props.routineHostTimezone);
    const plainSchedule = formatPlainScheduleSummary(routine.schedule);
    return (
      <div key={routine.id} className={`chat-row work-thread-row routine-row ${selected ? "selected" : ""}`}>
        <button
          type="button"
          className="chat-row-open"
          aria-current={selected ? "page" : undefined}
          onClick={() => props.onOpenRoutine?.(routine.id)}
        >
          <span className="work-row-title">{routine.title}</span>
          <span className="work-row-meta routine-row-meta">
            <span
              className={`routine-row-when ${fuzzy ? "is-fuzzy" : ""}`}
              title={plainSchedule}
            >
              {fuzzy ? aroundLabel(nextLabel) : nextLabel}
            </span>
            {recurring && (
              <span
                className="routine-row-repeat"
                aria-label="Repeating"
                title={plainSchedule}
              >
                <Repeat size={11} aria-hidden="true" />
              </span>
            )}
          </span>
        </button>
      </div>
    );
  }

  function renderRoutineRunRow(run: RoutineRunSummary) {
    const selected = selectedRoutineRunId === run.id;
    const active = run.status === "queued" || run.status === "running";
    const failed = run.status === "failed";
    const unreadFailure = failed && !run.error_seen_at;
    const stamp = formatRunTimestamp(
      run.finished_at ?? run.started_at ?? run.created_at,
      props.routineHostTimezone,
    );
    return (
      <div
        key={run.id}
        className={`chat-row work-thread-row routine-run-row ${selected ? "selected" : ""} ${unreadFailure ? "is-unread-error" : ""}`}
      >
        <button
          type="button"
          className="chat-row-open"
          aria-current={selected ? "page" : undefined}
          onClick={() => props.onOpenRoutineRun?.(run.id)}
        >
          <span className="work-row-top">
            <span className="routine-run-source">
              {run.source === "heartbeat" ? (
                <>
                  <HeartPulse size={11} aria-hidden="true" />
                  Automatic check-in
                </>
              ) : (
                "Routine"
              )}
            </span>
            <time className="work-row-time" dateTime={run.finished_at ?? run.created_at}>
              {stamp}
            </time>
          </span>
          <span className="work-row-title">{run.routine_title_snapshot}</span>
          <span className="work-row-meta">
            {active ? (
              <span className="work-row-status is-active">
                <span className="work-step-spinner small" aria-hidden="true" />
                {routineRunStatusLabel(run.status)}
              </span>
            ) : failed ? (
              <span className="routine-run-error-badge">
                <AlertCircle size={11} aria-hidden="true" />
                Failed
              </span>
            ) : (
              <span className="work-row-status">{routineRunStatusLabel(run.status)}</span>
            )}
            {unreadFailure && (
              <span
                className="routine-error-dot inline"
                aria-label="Not seen yet"
                title="Not seen yet"
              />
            )}
          </span>
        </button>
      </div>
    );
  }

  function renderShelf(shelf: Shelf, label: string, threads: WorkThread[]) {
    const open = isOpen(shelf);
    const shown = shelf === "settled" ? threads.slice(0, settledLimit) : threads;
    return (
      <div className="work-shelf" data-bucket={shelf}>
        <button
          type="button"
          className="work-shelf-toggle"
          aria-expanded={open}
          onClick={() => toggleShelf(shelf)}
        >
          <span className="work-shelf-label">{label}</span>
          <span className="work-shelf-count">{threads.length}</span>
          <ChevronDown size={13} className="work-shelf-chevron" aria-hidden="true" />
        </button>
        {open && (
          <div className="work-shelf-list">
            {shown.map((thread) => renderThreadRow(thread))}
            {shelf === "settled" && threads.length > shown.length && (
              <button
                type="button"
                className="work-show-more"
                onClick={() => setSettledLimit((n) => n + SETTLED_PAGE)}
              >
                Show more tasks
              </button>
            )}
          </div>
        )}
      </div>
    );
  }

  function renderRoutineShelf(
    shelf: RoutineShelf,
    label: string,
    runs: RoutineRunSummary[],
    count: number,
  ) {
    const open = isRoutineShelfOpen(shelf);
    const showErrorDot = shelf === "settled" && unreadFailedCount > 0 && !open;
    return (
      <div className="work-shelf" data-routine-bucket={shelf}>
        <button
          type="button"
          className="work-shelf-toggle"
          aria-expanded={open}
          onClick={() => toggleRoutineShelf(shelf)}
        >
          <span className="work-shelf-label">{label}</span>
          {showErrorDot && (
            <span
              className="routine-error-dot inline"
              aria-label={failedRunsLabel(unreadFailedCount)}
            />
          )}
          <span className="work-shelf-count">{count}</span>
          <ChevronDown size={13} className="work-shelf-chevron" aria-hidden="true" />
        </button>
        {open && (
          <div className="work-shelf-list">
            {runs.length === 0 ? (
              <p className="panel-hint work-empty-hint">
                {searching ? "No past runs found" : "No past runs yet"}
              </p>
            ) : (
              runs.map((run) => renderRoutineRunRow(run))
            )}
            {shelf === "settled" && !searching && props.settledRoutineRunsHasMore && (
              <button
                type="button"
                className="work-show-more"
                disabled={props.loadingMoreSettledRuns}
                onClick={() => props.onLoadMoreSettledRuns?.()}
              >
                {props.loadingMoreSettledRuns ? "Loading…" : "Show more runs"}
              </button>
            )}
          </div>
        )}
      </div>
    );
  }

  return (
    <>
      <div className="panel-head">
        <span className="brand">
          <span className="logo" aria-hidden="true"><i /><i /><i /><i /></span>
          Kadan
        </span>
        {props.onCollapse && (
          <button
            type="button"
            className="icon desktop-only sidebar-collapse-btn"
            aria-label="Hide sidebar"
            title="Hide sidebar"
            onClick={props.onCollapse}
          >
            <PanelLeftClose size={16} aria-hidden="true" />
          </button>
        )}
        <button className="icon mobile-only" aria-label="Close menu" title="Close menu" ref={props.closeRef} onClick={props.onClose}>
          <X size={18} />
        </button>
      </div>
      <nav className="panel-nav" aria-label="Views">
        <button
          className={`rich-nav-link ${page.name === "space" ? "selected" : ""} ${serverDisconnected ? "is-disconnected" : ""}`}
          disabled={!key && !serverDisconnected}
          aria-current={page.name === "space" ? "page" : undefined}
          onClick={() => props.onPage("space")}
        >
          <span className="member-stack" aria-hidden="true">
            <NavTile hue={174} size={24}><LayoutGrid size={14} /></NavTile>
          </span>
          <span className="rich-nav-name">Space</span>
        </button>
        <button
          className={`rich-nav-link ${page.name === "sites" ? "selected" : ""} ${serverDisconnected ? "is-disconnected" : ""}`}
          disabled={!key && !serverDisconnected}
          aria-current={page.name === "sites" ? "page" : undefined}
          onClick={() => props.onPage("sites")}
        >
          <span className="member-stack" aria-hidden="true">
            <NavTile hue={336} size={24}><Globe size={14} /></NavTile>
          </span>
          <span className="rich-nav-name">Sites</span>
          {sites.length > 0 && <span className="member-count">{sites.length}</span>}
        </button>
        <button
          className={`rich-nav-link ${page.name === "plugins" ? "selected" : ""} ${serverDisconnected ? "is-disconnected" : ""}`}
          disabled={!key && !serverDisconnected}
          aria-current={page.name === "plugins" ? "page" : undefined}
          onClick={() => props.onPage("plugins")}
        >
          <span className="member-stack" aria-hidden="true">
            <NavTile hue={38} size={24}><Puzzle size={14} /></NavTile>
          </span>
          <span className="rich-nav-name">Plugins</span>
          {plugins.length > 0 && <span className="member-count">{plugins.length}</span>}
          {pluginTrouble && (
            <span className="unread-dot warn" role="status" aria-label="A plugin needs attention." title="A plugin needs attention." />
          )}
        </button>
        <button
          className={`rich-nav-link server-settings-trigger ${page.name === "settings" ? "selected" : ""}`}
          aria-current={page.name === "settings" ? "page" : undefined}
          onClick={() => props.onPage("settings")}
        >
          <span className="member-stack" aria-hidden="true">
            <NavTile hue={252} size={24}><Settings size={14} /></NavTile>
          </span>
          <span className="rich-nav-name">Settings</span>
        </button>
      </nav>

      <div className="sidebar-mode-bar">
        <div className="choice sidebar-mode-choice" role="tablist" aria-label="Agents, chats, tasks, and routines">
          <button
            type="button"
            role="tab"
            aria-selected={activeMode === "agents"}
            className={activeMode === "agents" ? "selected" : ""}
            onClick={() => selectMode("agents")}
          >
            <span>Agents</span>
            {activeMode !== "agents" && (props.chatUnread || props.groupChatUnread || props.directUnread.size > 0) && (
              <span className="unread-dot" role="status" aria-label="New messages" />
            )}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeMode === "chats"}
            className={activeMode === "chats" ? "selected" : ""}
            onClick={() => selectMode("chats")}
          >
            <span>Chats</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeMode === "threads"}
            className={activeMode === "threads" ? "selected" : ""}
            onClick={() => selectMode("threads")}
          >
            <span>Tasks</span>
            {activeMode !== "threads" && tasksBadge()}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeMode === "routines"}
            className={activeMode === "routines" ? "selected" : ""}
            onClick={() => selectMode("routines")}
          >
            <span>Routines</span>
            {unreadFailedCount > 0 && (
              <span
                className="routine-error-dot"
                role="status"
                aria-label={failedRunsLabel(unreadFailedCount)}
                title={failedRunsLabel(unreadFailedCount)}
              />
            )}
          </button>
        </div>
      </div>
      {activeMode !== "agents" && (
        <div className="sidebar-search-row">
          <label className="sidebar-search">
            <Search size={15} aria-hidden="true" />
            <input
              type="search"
              aria-label={
                activeMode === "chats"
                  ? "Search chats"
                  : activeMode === "routines"
                    ? "Search routines"
                    : "Search tasks"
              }
              placeholder={
                activeMode === "chats"
                  ? "Search chats"
                  : activeMode === "routines"
                    ? "Search routines"
                    : "Search tasks"
              }
              value={activeMode === "chats" ? chatQuery : query}
              onChange={(e) => {
                const next = e.target.value;
                if (activeMode === "chats") {
                  if (props.onRegularChatQueryChange) props.onRegularChatQueryChange(next);
                  else setQuery(next);
                } else {
                  setQuery(next);
                }
              }}
            />
          </label>
          <Button
            className={`sidebar-new-btn ${
              activeMode === "chats"
                ? page.name === "regular-chat" && !page.threadId
                  ? "selected"
                  : ""
                : page.name === "work-new"
                  ? "selected"
                  : ""
            }`}
            aria-label={
              activeMode === "chats"
                ? "New chat"
                : activeMode === "routines"
                  ? "New routine"
                  : "New task"
            }
            title={
              activeMode === "chats"
                ? "New chat"
                : activeMode === "routines"
                  ? "New routine"
                  : "New task"
            }
            disabled={(activeMode === "routines" || activeMode === "chats") && (!key || serverDisconnected)}
            onClick={() => {
              if (activeMode === "chats") {
                props.onNewRegularChat?.();
              } else {
                props.onNewWorkThread?.(activeMode === "routines" ? "routine" : "work");
              }
            }}
          >
            <Plus size={15} aria-hidden="true" />
          </Button>
        </div>
      )}

      {activeMode === "agents" ? (
        <nav className="panel-scroll panel-nav sidebar-agents" aria-label="Agents">
          {props.networkAgents && props.networkAgents.length > 0 ? (
            props.networkAgents.map((netAgent) => {
              const isOwnLocal =
                Boolean(props.thisMachineId && netAgent.machine_id === props.thisMachineId) ||
                (!props.thisMachineId && netAgent.role === "host");
              const isSelectedMachine = props.activeMachineId
                ? props.activeMachineId === netAgent.machine_id
                : isOwnLocal;
              const selected =
                (page.name === "chat" && isSelectedMachine) ||
                (page.name === "network-chat" && page.machineId === netAgent.machine_id);
              const showComputerSub = (props.networkAgents?.length ?? 0) > 1;
              const isOnline = isOwnLocal ? !serverDisconnected || Boolean(props.localAgentEnabled) : netAgent.online;
              return (
                <button
                  key={netAgent.machine_id}
                  className={`agent-link ${selected ? "selected" : ""} ${!isOnline ? "is-disconnected" : ""}`}
                  aria-current={selected ? "page" : undefined}
                  onClick={() => {
                    if (props.onOpenNetworkAgent) {
                      props.onOpenNetworkAgent(netAgent.machine_id);
                    } else if (isOwnLocal) {
                      props.onPage("chat");
                    }
                  }}
                >
                  <span className="agent-link-pet" aria-hidden="true">
                    {netAgent.has_cached_pet && netAgent.pet_url ? (
                      <NetworkAgentPet
                        agent={netAgent}
                        state={!isOnline || (isSelectedMachine && props.heartbeatPulsing) ? "waiting" : "idle"}
                        size={24}
                      />
                    ) : isSelectedMachine ? (
                      <Pet
                        sheet={sheet}
                        state={!isOnline || props.heartbeatPulsing ? "waiting" : "idle"}
                        size={24}
                      />
                    ) : (
                      <NetworkAgentPet
                        agent={netAgent}
                        state={isOnline ? "idle" : "waiting"}
                        size={24}
                      />
                    )}
                  </span>
                  <span className="agent-link-text">
                    <span className="agent-link-name">{netAgent.display_name}</span>
                    {showComputerSub && (
                      <span className="agent-link-sub">{netAgent.computer_name}</span>
                    )}
                  </span>
                  {!isOnline ? (
                    <span className="agent-link-hint">Offline</span>
                  ) : netAgent.queued_count > 0 ? (
                    <span className="agent-link-hint">{netAgent.queued_count} queued</span>
                  ) : (
                    isSelectedMachine && props.chatUnread && (
                      <span className="unread-dot" role="status" aria-label="New messages" />
                    )
                  )}
                </button>
              );
            })
          ) : props.localAgentEnabled === false ? null : (
            (agent || serverDisconnected) && (
              <button
                className={`agent-link ${page.name === "chat" ? "selected" : ""} ${serverDisconnected ? "is-disconnected" : ""}`}
                disabled={!key && !serverDisconnected}
                aria-current={page.name === "chat" ? "page" : undefined}
                onClick={() => props.onPage("chat")}
              >
                <span className="agent-link-pet" aria-hidden="true">
                  <Pet
                    sheet={sheet}
                    state={serverDisconnected || props.heartbeatPulsing ? "waiting" : "idle"}
                    size={24}
                  />
                </span>
                <span className="agent-link-name">
                  {agent?.name || props.rememberedAgentName || "Kadan"}
                </span>
                {serverDisconnected ? (
                  <span className="agent-link-hint">Not connected</span>
                ) : (
                  props.chatUnread && <span className="unread-dot" role="status" aria-label="New messages" />
                )}
              </button>
            )
          )}
          {props.directChats.map(({ participant }) => {
            const current = page.name === "direct" && page.participantId === participant.id;
            return (
              <button
                key={participant.id}
                className={`agent-link direct-link ${current ? "selected" : ""}`}
                aria-current={current ? "page" : undefined}
                onClick={() => props.onOpenDirect(participant.id)}
              >
                <ParticipantAvatar participant={participant} size={30} />
                <span className="agent-link-name">{participant.display_name}</span>
                {props.directUnread.has(participant.id) && (
                  <span className="unread-dot" role="status" aria-label={`New messages from ${participant.display_name}`} />
                )}
              </button>
            );
          })}
          <div className="sidebar-agents-pinned">
            <button
              className={`rich-nav-link group-chat-link ${page.name === "group-chat" ? "selected" : ""} ${serverDisconnected ? "is-disconnected" : ""}`}
              disabled={!key && !serverDisconnected}
              aria-current={page.name === "group-chat" ? "page" : undefined}
              onClick={() => props.onPage("group-chat")}
            >
              <span className="member-stack" aria-hidden="true">
                <NavTile hue={205} size={30}><Users size={15} /></NavTile>
              </span>
              <span className="rich-nav-name">Group Chat</span>
              {groupMembers.length > 1 && (
                <span className="member-count" title={`You and ${groupMembers.length} agents`}>
                  {groupMembers.length + 1}
                </span>
              )}
              {props.groupChatUnread && <span className="unread-dot" role="status" aria-label="New messages" />}
            </button>
          </div>
        </nav>
      ) : activeMode === "chats" ? (
        <section className="panel-scroll work-sidebar regular-chats-sidebar" aria-label="Chats">
          {serverDisconnected && !props.regularChatsLoaded ? (
            <p className="panel-hint work-empty-hint">
              Chats need Kadan to be connected.
            </p>
          ) : props.regularChatsLoading && !props.regularChatsLoaded ? (
            <p className="panel-hint work-empty-hint" role="status">
              Loading chats…
            </p>
          ) : props.regularChatsLoaded === false ? (
            <ProblemMessage error={props.regularChatsProblem} onRetry={props.onRetry} />
          ) : (
            <>
              <ProblemMessage error={renameChatError} onDismiss={() => setRenameChatError("")} />
              {regularChats.length === 0 ? (
                <p className="panel-hint work-empty-hint" role={props.regularChatsLoading ? "status" : undefined}>
                  {props.regularChatsLoading
                    ? "Searching chats…"
                    : searchingChats
                      ? "No chats found"
                      : "No chats yet"}
                </p>
              ) : (
                <div className="work-active regular-chats-list">
                  {regularChats.map((thread) => renderRegularChatRow(thread))}
                </div>
              )}
              {props.regularChatsHasMore && (
                <button
                  type="button"
                  className="work-show-more"
                  disabled={props.loadingMoreRegularChats}
                  onClick={() => props.onLoadMoreRegularChats?.()}
                >
                  {props.loadingMoreRegularChats ? "Loading…" : "Show more chats"}
                </button>
              )}
            </>
          )}
        </section>
      ) : activeMode === "threads" ? (
        <section className="panel-scroll work-sidebar" aria-label="Tasks">
          {props.tasksLoaded === false ? (
            <ProblemMessage error={props.tasksProblem} onRetry={props.onRetry} />
          ) : (
            <>
              <div className="work-active" data-bucket="default">
                {buckets.default.length > 0 && (
                  <p className="work-group-heading">
                    <span>Needs you</span>
                    <span className="work-shelf-count">{buckets.default.length}</span>
                  </p>
                )}
                {buckets.default.length === 0 ? (
                  <p className="panel-hint work-empty-hint">
                    {searching ? "No tasks found" : "No tasks yet"}
                  </p>
                ) : (
                  buckets.default.map((thread) => renderThreadRow(thread))
                )}
              </div>
              <div className="work-shelves">
                {buckets.working.length > 0 && renderShelf("working", "In progress", buckets.working)}
                {buckets.snoozed.length > 0 && renderShelf("snoozed", "Later", buckets.snoozed)}
                {renderShelf("settled", "Done", buckets.settled)}
              </div>
            </>
          )}
        </section>
      ) : (
        <section className="panel-scroll work-sidebar routine-sidebar" aria-label="Routines">
          {serverDisconnected && !props.routinesLoaded ? (
            <p className="panel-hint work-empty-hint">
              Routines need Kadan to be connected.
            </p>
          ) : props.routinesLoaded === false ? (
            <ProblemMessage error={props.routinesProblem} onRetry={props.onRetry} />
          ) : (
            <>
              {visibleRunningRuns.length > 0 &&
                renderRoutineShelf("running", "Running", visibleRunningRuns, visibleRunningRuns.length)}

              <div className="routine-bucket-group" data-routine-bucket="upcoming">
                {groupedRoutines.upcoming.length > 0 ? (
                  <>
                    <div className="routine-group-label">Today or tomorrow</div>
                    {groupedRoutines.upcoming.map((routine) => renderRoutineRow(routine))}
                  </>
                ) : (
                  groupedRoutines.later.length === 0 && (
                    <p className="panel-hint work-empty-hint">
                      {searching ? "No routines found" : "No routines yet"}
                    </p>
                  )
                )}
              </div>

              {groupedRoutines.later.length > 0 && (
                <div className="routine-bucket-group" data-routine-bucket="later">
                  <div className="routine-group-label">After tomorrow</div>
                  {groupedRoutines.later.map((routine) => renderRoutineRow(routine))}
                </div>
              )}

              <div className="work-shelves">
                {renderRoutineShelf("settled", "Past runs", visibleSettledRuns, settledRunsCount)}
              </div>
            </>
          )}
        </section>
      )}

      <SidebarPetStage
        agent={agent}
        page={page}
        status={status}
        busy={props.busy}
        heartbeatPulsing={props.heartbeatPulsing}
        groupChat={props.groupChat}
        directChats={props.directChats}
        networkAgents={props.networkAgents}
        rememberedAgentName={props.rememberedAgentName}
        attention={attention}
        serverConnection={props.serverConnection}
        onRetry={props.onRetry}
        onPage={(name) => props.onPage(name)}
        onOpenDirect={props.onOpenDirect}
        onOpenNetworkAgent={props.onOpenNetworkAgent}
        onOpenSettings={props.onOpenSettings}
        onEditPet={props.onEditPet ?? (() => {})}
      />

      {(serverDisconnected || attention) && (
        <div className="sidebar-mobile-attention mobile-only">
          {serverDisconnected ? (
            <div className="sidebar-attention" role="status">
              <span>
                {props.serverConnection?.state === "auth_required"
                  ? "Sign in to connect."
                  : "Not connected."}
              </span>
              {props.serverConnection?.state === "auth_required" ? (
                <button
                  type="button"
                  className="button"
                  onClick={props.serverConnection.openSignIn}
                >
                  Sign in
                </button>
              ) : (
                <button type="button" className="button" onClick={props.onRetry}>
                  Try again
                </button>
              )}
            </div>
          ) : attention && (
            <div className="sidebar-attention" role="status">
              <span>{attention.message}</span>
              {attention.action && (
                <button
                  type="button"
                  className="button"
                  onClick={() => props.onOpenSettings(attention.action!.section)}
                >
                  {attention.action.label}
                </button>
              )}
              {attention.retry && (
                <button type="button" className="button" onClick={props.onRetry}>
                  Try again
                </button>
              )}
            </div>
          )}
        </div>
      )}
      {deletingChat && (
        <ConfirmDialog
          title={`Delete "${deletingChat.title}"?`}
          message="This chat and all of its messages will be permanently deleted. This can't be undone."
          confirm="Delete"
          tone="danger"
          onConfirm={async () => {
            await props.onDeleteRegularChat?.(deletingChat);
          }}
          onClose={() => setDeletingChat(null)}
        />
      )}
    </>
  );
}
