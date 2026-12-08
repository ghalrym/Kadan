import { useCallback, useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { Menu, PanelLeftOpen } from "lucide-react";
import { agentPath, api, setAgentApiTarget } from "./api";
import {
  canManageConnections,
  getDesktopServerConfig,
  installDesktopUpdate,
  getHostLogs,
  isDesktopApp,
  type DesktopLocalAgentStatus,
  type ServerUpdateStatus,
} from "./desktop";
import {
  agentApiTargetForMachine,
  listNetworkAgents,
  type NetworkAgentPublic,
} from "./networkAgents";
import NetworkAgentChat from "./NetworkAgentChat";
import NetworkAgentSwitcher from "./NetworkAgentSwitcher";
import { latestConversation } from "./agentRuns";
import { pickConversation } from "./conversations";
import type { Agent, ConversationSummary, PetJob, Resource, Status } from "./types";
import Chat from "./Chat";
import DirectChat from "./DirectChat";
import GroupChat from "./GroupChat.tsx";
import Pet, { agentPet } from "./Pet.tsx";
import { agentHue } from "./pet";
import PetEditor from "./PetEditor";
import Plugins from "./Plugins";
import RegularChatView from "./RegularChatView";
import {
  EMPTY_REGULAR_CHATS,
  REGULAR_CHAT_PAGE_SIZE,
  appendRegularChatsPage,
  deleteRegularChat,
  listRegularChats,
  removeRegularChat,
  renameRegularChat,
  upsertRegularChat,
  type RegularChatListState,
} from "./regularChat";
import Sidebar, { type Page, type SidebarMode } from "./Sidebar";
import SitesLibrary from "./SitesLibrary";
import type { Site } from "./sites";
import SpaceLibrary from "./SpaceLibrary";
import ServerSettings, { runLocationLabel } from "./ServerSettings";
import SettingsPage from "./SettingsPage";
import { parseSettingsHash, type SettingsSectionId } from "./settings/sections";
import WorkThreadView from "./WorkThreadView";
import NewRoutineView from "./NewRoutineView";
import RoutineDetailView from "./RoutineDetailView";
import RoutineRunView from "./RoutineRunView";
import {
  listWorkMachines,
  listWorkThreads,
  organizeWorkThread,
  parseWorkHash,
  type WorkThread,
} from "./work";
import {
  EMPTY_SETTLED_RUNS,
  appendSettledRunsPage,
  getHeartbeatState,
  type AgentHeartbeatView,
  listRoutineRuns,
  listRoutines,
  mergeSettledRunsRefresh,
  type RoutineRunSummary,
  type RoutineView,
  type SettledRunsState,
} from "./routines";
import { PetContext, usePetRefJob } from "./PetContext";
import ProfileDialog from "./ProfileDialog";
import { AgentSettingsContext, type AgentSettings, type AgentSettingsView } from "./agentSettings";
import ProblemMessage, { ProblemDetails } from "./ProblemMessage";
import { Loading, Notice } from "./ui";
import { describeProblem, hasProblem, helpTaskPrompt, setHelpHandler, type HelpRequest } from "./problem";
import { useChatUnread, useDirectChats, useGroupChatSummary, useNavPreviews, useProfile } from "./community";
import { saveProfile } from "./profile";
import { useReloadOnReturn } from "./reloadOnReturn";
import {
  readRememberedAgentName,
  rememberAgentName,
  useServerConnection,
} from "./serverConnection";

/** Animate a view change, letting the agent's pet glide between layouts. */
function transition(update: () => void) {
  // Settings › Appearance › Reduce motion, or the computer's own setting.
  const reduced =
    document.documentElement?.dataset?.motion === "reduced" ||
    matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!document.startViewTransition || reduced)
    return update();
  document.startViewTransition(() => flushSync(update));
}

export default function App() {
  const serverConnection = useServerConnection();
  const serverDisconnected = serverConnection.state !== "connected";
  const serverConnectionRef = useRef(serverConnection);
  serverConnectionRef.current = serverConnection;
  // Kadan has a single agent per computer: the first one the targeted API returns.
  const [agent, setAgent] = useState<Agent | null>(null);
  const [pets, setPets] = useState<Record<string, PetJob | null>>({});
  const [editingPet, setEditingPet] = useState(false);
  const petSelectionRevision = useRef(0);
  const petReadRevision = useRef(0);
  const pendingPetSelection = useRef(0);
  /** The agent's single persistent chat, remembered with the agent it belongs to. */
  const [selection, setSelection] = useState<{ owner: string; id: string } | null>(null);
  const [chain, setChain] = useState<Resource | null>(null);
  const [page, setPage] = useState<Page>(() => {
    const hash = typeof window !== "undefined" ? window.location?.hash ?? "" : "";
    const hashThread = parseWorkHash(hash);
    if (hashThread) return { name: "work-thread", threadId: hashThread };
    const settingsLink = parseSettingsHash(hash);
    if (settingsLink) return { name: "settings", section: settingsLink.section, linked: true };
    const initialLocalOffline =
      isDesktopApp() &&
      serverConnection.mode === "connect" &&
      Boolean(serverConnection.localAgentEnabled) &&
      Boolean(serverConnection.localAgentReady);
    return serverDisconnected && !initialLocalOffline ? { name: "work-new", mode: "work" } : { name: "chat" };
  });
  const [status, setStatus] = useState<Status | null>(null);
  const [error, setError] = useState<unknown>("");
  const [petError, setPetError] = useState<{ key: string; error: unknown } | null>(null);
  const [petRetry, setPetRetry] = useState(0);
  const [loading, setLoading] = useState(() => {
    const initialLocalOffline =
      isDesktopApp() &&
      serverConnection.mode === "connect" &&
      Boolean(serverConnection.localAgentEnabled) &&
      Boolean(serverConnection.localAgentReady);
    return !(serverDisconnected && !initialLocalOffline);
  });
  const [busy, setBusy] = useState(false);
  const [menu, setMenu] = useState(false);
  const [mobile, setMobile] = useState(() => matchMedia("(max-width: 760px)").matches);
  const navigation = useRef<HTMLElement>(null);
  const openNavigation = useRef<HTMLButtonElement>(null);
  const closeNavigation = useRef<HTMLButtonElement>(null);
  const [resourceRevision, setResourceRevision] = useState(0);
  const key = agent?.key ?? "";
  const [resourceOwner, setResourceOwner] = useState("");
  const [serverSettingsOpen, setServerSettingsOpen] = useState(false);
  const [desktopHost, setDesktopHost] = useState("");
  const [updateNotice, setUpdateNotice] = useState("");
  const handledDesktopUpdateId = useRef<string | null>(null);
  const [workThreads, setWorkThreads] = useState<WorkThread[]>([]);
  const [workMachinesCount, setWorkMachinesCount] = useState(0);
  const { profile, setProfile, reload: reloadProfile } = useProfile(!!agent);
  const profileRef = useRef(profile);
  profileRef.current = profile;
  const [editingProfile, setEditingProfile] = useState(false);
  const [editingUserPet, setEditingUserPet] = useState(false);
  const [sidebarMode, setSidebarMode] = useState<SidebarMode>("threads");
  const [routines, setRoutines] = useState<RoutineView[]>([]);
  const [routineHostTimezone, setRoutineHostTimezone] = useState<string | null>(null);
  const [runningRoutineRuns, setRunningRoutineRuns] = useState<RoutineRunSummary[]>([]);
  const [settledRoutineState, setSettledRoutineState] = useState<SettledRunsState>(EMPTY_SETTLED_RUNS);
  const [loadingMoreSettledRuns, setLoadingMoreSettledRuns] = useState(false);
  const [unreadFailedRoutineRuns, setUnreadFailedRoutineRuns] = useState(0);
  const [heartbeat, setHeartbeat] = useState<AgentHeartbeatView | null>(null);
  const requestHeartbeat = useRef<() => void>(() => {});
  const [heartbeatPulsing, setHeartbeatPulsing] = useState(false);
  /** A part of Settings › Your agent another screen asked to open. */
  const [agentSettingsView, setAgentSettingsView] = useState<AgentSettingsView | null>(null);
  /** The person's pet editor was opened from their profile, which comes back when it closes. */
  const [userPetFromProfile, setUserPetFromProfile] = useState(false);
  /** Until the task and routine lists load once, a failed load is shown as a problem, never as an empty list. */
  const [tasksLoaded, setTasksLoaded] = useState(false);
  const [tasksProblem, setTasksProblem] = useState<unknown>("");
  const [routinesLoaded, setRoutinesLoaded] = useState(false);
  const [routinesProblem, setRoutinesProblem] = useState<unknown>("");
  const [localAgentOverride, setLocalAgentOverride] = useState<boolean | undefined>(undefined);
  const [networkAgents, setNetworkAgents] = useState<NetworkAgentPublic[]>([]);
  const [selectedMachineId, setSelectedMachineId] = useState<string | null>(
    () => (serverConnection.localAgentEnabled ? (serverConnection.machineId ?? null) : null),
  );
  const localAgentEnabled = localAgentOverride ?? serverConnection.localAgentEnabled;
  const localAgentAvailableOffline =
    isDesktopApp() &&
    serverConnection.mode === "connect" &&
    Boolean(localAgentEnabled) &&
    Boolean(serverConnection.localAgentReady);
  const agentDisconnected = serverDisconnected && !localAgentAvailableOffline;
  const userPetJob = usePetRefJob(profile.pet);
  const groupChat = useGroupChatSummary(!!agent, page.name === "group-chat");
  const directChats = useDirectChats(!!agent, page.name === "direct" ? page.participantId : null);
  const openDirectId = page.name === "direct" ? page.participantId : null;
  useEffect(() => {
    // A removed or paused agent's private chat closes back to the main chat.
    if (openDirectId && directChats.loaded && !directChats.chats.some((chat) => chat.participant.id === openDirectId)) {
      setPage({ name: "chat" });
    }
  }, [openDirectId, directChats.loaded, directChats.chats]);
  const chatId = selection?.owner === key ? selection.id : null;
  const chatUnread = useChatUnread(
    key,
    chatId,
    chain && chain.id === chatId ? chain.messages.length : null,
    page.name === "chat",
  );
  const desktopMode = isDesktopApp();
  const canSwitchComputer =
    desktopMode || (typeof canManageConnections === "function" && canManageConnections());
  // Help on any problem opens a new task with the problem quoted, ready for a working coding tool.
  const [helpDraft, setHelpDraft] = useState<{ id: number; text: string } | null>(null);
  const [leftCollapsed, setLeftCollapsed] = useState(() => {
    try { return localStorage.getItem("kadan:left-sidebar-collapsed") === "1"; } catch { return false; }
  });
  const [chatDraftRequest, setChatDraftRequest] = useState<{ id: number; text: string } | null>(null);
  const [sitesPreviewOverride, setSitesPreviewOverride] = useState<{ scope: string; sites: Site[] } | null>(null);
  const baseNavPreviews = useNavPreviews(key, page.name);
  const sitesPreviewScope = `${selectedMachineId ?? ""}:${key}`;
  const navPreviews =
    sitesPreviewOverride && sitesPreviewOverride.scope === sitesPreviewScope
      ? { ...baseNavPreviews, sites: sitesPreviewOverride.sites }
      : baseNavPreviews;
  const [regularChatsState, setRegularChatsState] = useState<RegularChatListState>(EMPTY_REGULAR_CHATS);
  const [regularChatsLoaded, setRegularChatsLoaded] = useState(false);
  const [regularChatsLoading, setRegularChatsLoading] = useState(false);
  const [loadingMoreRegularChats, setLoadingMoreRegularChats] = useState(false);
  const [regularChatsProblem, setRegularChatsProblem] = useState<unknown>("");
  const [regularChatQuery, setRegularChatQuery] = useState("");
  const [regularChatInstance, setRegularChatInstance] = useState(0);
  const regularChatRequestSeq = useRef(0);
  const regularChatQueryRef = useRef(regularChatQuery);
  regularChatQueryRef.current = regularChatQuery;
  const lastNonSettingsPage = useRef<Page>({ name: "chat" });
  useEffect(() => {
    if (page.name !== "settings") lastNonSettingsPage.current = page;
  }, [page]);
  const toggleLeftCollapsed = () => {
    setLeftCollapsed((prev) => {
      const next = !prev;
      try { localStorage.setItem("kadan:left-sidebar-collapsed", next ? "1" : "0"); } catch {}
      return next;
    });
  };
  const settingsTakeover = !mobile && page.name === "settings";
  const sidebarHidden = (!mobile && leftCollapsed) || settingsTakeover;
  const sidebarPetDocked = !mobile && !sidebarHidden;
  const visibleNetworkAgents: NetworkAgentPublic[] = (() => {
    if (!desktopMode || !localAgentEnabled || !serverConnection.machineId) {
      return networkAgents;
    }
    if (networkAgents.some((a) => a.machine_id === serverConnection.machineId)) {
      return networkAgents;
    }
    const localName =
      (selectedMachineId === serverConnection.machineId ? agent?.name : null) ||
      readRememberedAgentName() ||
      "Kadan Agent";
    const nowIso = new Date().toISOString();
    const localEntry: NetworkAgentPublic = {
      machine_id: serverConnection.machineId,
      computer_name: "This computer",
      role: serverConnection.mode === "connect" ? "remote" : "host",
      agent_enabled: true,
      display_name: localName,
      effective_display_name: localName,
      online: true,
      last_seen_at: nowIso,
      model_readiness: "unknown",
      pet_id: null,
      pet_name: null,
      pet_hash: null,
      has_cached_pet: false,
      pet_url: null,
      last_agent_seq: 0,
      message_count: 0,
      queued_count: 0,
      group_chat_participant_id: null,
      version: 1,
      created_at: nowIso,
      updated_at: nowIso,
    };
    return [localEntry, ...networkAgents];
  })();

  const activeApiTarget = agentApiTargetForMachine({
    targetMachineId: selectedMachineId,
    agents: visibleNetworkAgents,
    desktopMode,
    desktopRunMode: serverConnection.mode,
    thisMachineId: serverConnection.machineId,
    localAgentEnabled,
  });
  setAgentApiTarget(activeApiTarget);
  const activeApiTargetKey =
    activeApiTarget.kind === "relay"
      ? `relay:${activeApiTarget.machineId}`
      : activeApiTarget.kind;
  const lastApiTargetKey = useRef(activeApiTargetKey);

  const resetScopedAgentState = useCallback(() => {
    ++refreshRevision.current;
    ++petSelectionRevision.current;
    pendingPetSelection.current = 0;
    setSelection(null);
    setChain(null);
    setResourceOwner("");
    setPets({});
    setError("");
    setPetError(null);
    setRoutines([]);
    setRoutinesLoaded(false);
    setRoutinesProblem("");
    setRunningRoutineRuns([]);
    setSettledRoutineState(EMPTY_SETTLED_RUNS);
    setUnreadFailedRoutineRuns(0);
    setHeartbeatPulsing(false);
    setRegularChatsState(EMPTY_REGULAR_CHATS);
    setRegularChatsLoaded(false);
    setRegularChatsLoading(false);
    setRegularChatsProblem("");
    setRegularChatQuery("");
  }, []);

  useEffect(() => {
    if (lastApiTargetKey.current === activeApiTargetKey) return;
    lastApiTargetKey.current = activeApiTargetKey;
    resetScopedAgentState();
    setResourceRevision((rev) => rev + 1);
    void refreshAgent();
    void refreshStatus();
  }, [activeApiTargetKey, resetScopedAgentState]);

  const refreshNetworkAgents = useCallback(async () => {
    try {
      const list = await listNetworkAgents();
      setNetworkAgents(list);
      setSelectedMachineId((current) => {
        const ownId = serverConnectionRef.current.machineId;
        if (current && list.some((a) => a.machine_id === current)) return current;
        if (localAgentEnabled && ownId && current === ownId) return current;
        if (localAgentEnabled && ownId) return ownId;
        return list[0]?.machine_id ?? current;
      });
    } catch {
      // Older backend or disconnected server: keep current network roster or single-agent fallback.
    }
  }, [localAgentEnabled]);

  useEffect(() => {
    if (serverDisconnected) return;
    void refreshNetworkAgents();
    const timer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void refreshNetworkAgents();
    }, 15000);
    const onVisible = () => {
      if (document.visibilityState === "visible") void refreshNetworkAgents();
    };
    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
      document.addEventListener("visibilitychange", onVisible);
    }
    return () => {
      clearInterval(timer);
      if (typeof document !== "undefined" && typeof document.removeEventListener === "function") {
        document.removeEventListener("visibilitychange", onVisible);
      }
    };
  }, [serverDisconnected, refreshNetworkAgents]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onLocalAgentChanged = (event: Event) => {
      const detail = (event as CustomEvent<DesktopLocalAgentStatus | undefined>).detail;
      if (detail && typeof detail.local_agent_enabled === "boolean") {
        setLocalAgentOverride(detail.local_agent_enabled);
        if (detail.local_agent_enabled) {
          setAgentApiTarget({ kind: "local" });
          resetScopedAgentState();
          setSelectedMachineId(detail.machine_id);
          setResourceRevision((rev) => rev + 1);
          void refreshAgent();
          void refreshStatus();
        }
      }
      void refreshNetworkAgents();
      serverConnectionRef.current.retry();
    };
    window.addEventListener("kadan:local-agent-changed", onLocalAgentChanged);
    return () => window.removeEventListener("kadan:local-agent-changed", onLocalAgentChanged);
  }, [refreshNetworkAgents, resetScopedAgentState]);

  const activeNetworkAgent =
    visibleNetworkAgents.find((a) => a.machine_id === selectedMachineId) ?? null;
  const activeRemoteOffline =
    activeNetworkAgent !== null &&
    !activeNetworkAgent.online &&
    activeNetworkAgent.machine_id !== serverConnection.machineId;

  const selectNetworkMachine = useCallback(
    (machineId: string) => {
      const changed = machineId !== selectedMachineId;
      const nextTarget = agentApiTargetForMachine({
        targetMachineId: machineId,
        agents: visibleNetworkAgents,
        desktopMode,
        desktopRunMode: serverConnection.mode,
        thisMachineId: serverConnection.machineId,
        localAgentEnabled,
      });
      setAgentApiTarget(nextTarget);
      if (changed) {
        resetScopedAgentState();
      }
      setSelectedMachineId(machineId);
      const nextAgent = visibleNetworkAgents.find((a) => a.machine_id === machineId);
      if (!nextAgent || nextAgent.online || nextAgent.machine_id === serverConnection.machineId) {
        setResourceRevision((rev) => rev + 1);
      }
    },
    [
      selectedMachineId,
      visibleNetworkAgents,
      desktopMode,
      serverConnection.mode,
      serverConnection.machineId,
      localAgentEnabled,
      resetScopedAgentState,
    ],
  );
  const currentAgentKey = useRef(key);
  const agentKey = currentAgentKey;
  const refreshRevision = useRef(0);
  const selectedRef = useRef(selection);
  selectedRef.current = selection;
  const selectedId = selection?.owner === key ? selection.id : null;
  if (currentAgentKey.current !== key) {
    currentAgentKey.current = key;
    ++petSelectionRevision.current;
    pendingPetSelection.current = 0;
  }

  const refreshPetSelection = useCallback(async (agentKey: string, current: () => boolean = () => true, reportError = false) => {
    if (pendingPetSelection.current) return false;
    const revision = petSelectionRevision.current;
    const read = ++petReadRevision.current;
    const isCurrent = () => current() && agentKey === currentAgentKey.current
      && read === petReadRevision.current && revision === petSelectionRevision.current && !pendingPetSelection.current;
    try {
      const pet = await api<PetJob | null>(`${agentPath(agentKey)}/pet`);
      if (!isCurrent()) return false;
      setPets((rows) => rows[agentKey]?.id === pet?.id && rows[agentKey]?.version === pet?.version
        ? rows : { [agentKey]: pet });
      setPetError(null);
      return true;
    } catch (error) {
      if (reportError && isCurrent()) setPetError({ key: agentKey, error });
      throw error;
    }
  }, []);

  const selectPet = useCallback(async (agentKey: string, id: string | null) => {
    if (agentKey !== currentAgentKey.current) return;
    const revision = petSelectionRevision.current + 1;
    petSelectionRevision.current = revision;
    pendingPetSelection.current = revision;
    const apply = (pet: PetJob | null) => {
      if (agentKey === currentAgentKey.current && revision === petSelectionRevision.current) {
        setPets({ [agentKey]: pet });
        setPetError(null);
      }
    };
    try {
      try {
        apply(await api<PetJob | null>(`${agentPath(agentKey)}/pet`, { pet_id: id }, "PUT"));
      } catch (error) {
        // The write may have committed even when its response never arrived.
        const saved = await api<PetJob | null>(`${agentPath(agentKey)}/pet`);
        apply(saved);
        if ((saved?.id ?? null) !== id) throw error;
      }
    } finally {
      if (pendingPetSelection.current === revision) pendingPetSelection.current = 0;
    }
  }, []);
  const selectEditedPet = useCallback((id: string | null) => selectPet(key, id), [key, selectPet]);
  const refreshEditedPet = useCallback(async () => { await refreshPetSelection(key); }, [key, refreshPetSelection]);
  const selectUserPet = useCallback(async (id: string | null) => {
    try {
      setProfile(await saveProfile(profileRef.current, id ? { pet: { agent_key: key, pet_id: id } } : { clear_pet: true }));
    } catch (error) {
      // The write may have committed even when its response never arrived.
      await reloadProfile().catch(() => {});
      throw error;
    }
  }, [key, reloadProfile, setProfile]);

  useEffect(() => {
    if (!canSwitchComputer) return;
    void getDesktopServerConfig()
      .then((cfg) => setDesktopHost(runLocationLabel(cfg)))
      .catch(() => {});
  }, [canSwitchComputer]);

  useEffect(() => {
    if (typeof window === "undefined" || !window.visualViewport) return;
    const vv = window.visualViewport;
    let rafId = 0;
    const syncViewport = () => {
      const root = typeof document !== "undefined" ? document.documentElement : null;
      if (root?.style) {
        root.style.setProperty("--visual-vh", `${Math.round(vv.height)}px`);
        root.style.setProperty("--visual-top", `${Math.max(0, Math.round(vv.offsetTop))}px`);
      }
      const keyboardOpen = window.innerHeight - vv.height > 120;
      root?.classList?.toggle?.("is-keyboard-open", keyboardOpen);
      if (typeof window.scrollTo === "function" && (window.scrollY !== 0 || window.scrollX !== 0)) {
        window.scrollTo(0, 0);
      }
    };
    const scheduleSync = () => {
      syncViewport();
      if (typeof requestAnimationFrame === "function") {
        cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(syncViewport);
      }
    };
    syncViewport();
    vv.addEventListener?.("resize", scheduleSync);
    vv.addEventListener?.("scroll", scheduleSync);
    window.addEventListener?.("scroll", scheduleSync, { passive: true });
    return () => {
      if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(rafId);
      vv.removeEventListener?.("resize", scheduleSync);
      vv.removeEventListener?.("scroll", scheduleSync);
      window.removeEventListener?.("scroll", scheduleSync);
      const root = typeof document !== "undefined" ? document.documentElement : null;
      root?.classList?.remove?.("is-keyboard-open");
      root?.style?.removeProperty?.("--visual-vh");
      root?.style?.removeProperty?.("--visual-top");
    };
  }, []);

  useEffect(() => {
    if (!desktopMode) return;
    let active = true;
    const pollDesktopUpdates = async () => {
      try {
        const updateStatus = await api<ServerUpdateStatus>("/updates/status");
        if (!active) return;
        const pending = updateStatus?.pending_desktop_update;
        if (pending && pending.request_id !== handledDesktopUpdateId.current) {
          handledDesktopUpdateId.current = pending.request_id;
          setUpdateNotice(`Updating Kadan to ${pending.target_version}…`);
          await api("/updates/desktop/ack", { request_id: pending.request_id }, "POST").catch(() => {});
          try {
            const installed = await installDesktopUpdate();
            if (active && !installed.restarting) {
              setUpdateNotice("");
            }
          } catch (err) {
            if (active) {
              setUpdateNotice("");
              setError(err);
            }
          }
        }
      } catch {
        // Server may be restarting during an update; ignore transient poll errors.
      }
    };
    void pollDesktopUpdates();
    const timer = setInterval(() => void pollDesktopUpdates(), 10000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [desktopMode]);

  useEffect(() => {
    const query = matchMedia("(max-width: 760px)");
    const changed = () => {
      const focused = document.activeElement;
      if (query.matches && navigation.current?.contains(focused)) {
        openNavigation.current?.focus();
      } else if (!query.matches && focused === openNavigation.current) {
        document.getElementById("main")?.focus();
      }
      setMobile(query.matches);
      if (!query.matches) setMenu(false);
    };
    query.addEventListener("change", changed);
    return () => query.removeEventListener("change", changed);
  }, []);
  useEffect(() => {
    if (!menu || !mobile) return;
    closeNavigation.current?.focus();
    return () => {
      if (matchMedia("(max-width: 760px)").matches) openNavigation.current?.focus();
      else document.getElementById("main")?.focus();
    };
  }, [menu, mobile]);

  async function refreshStatus(quiet = false) {
    try {
      setStatus(await api<Status>("/status"));
    } catch {
      // A quiet reload that fails keeps what is on screen.
      if (quiet) return;
      setStatus({
        tsuchi: { state: "unavailable", message: "Can't connect to Kadan's storage." },
        hikari: { state: "unavailable", message: "Can't connect to Kadan's AI models.", model_id: null },
      });
    }
  }
  async function refreshAgent(quiet = false) {
    // A quiet reload never replaces a problem already on screen.
    if (quiet && hasProblem(error)) return;
    const revision = quiet ? refreshRevision.current : ++refreshRevision.current;
    if (!quiet) {
      setError("");
      setLoading(true);
    }
    try {
      const [first] = await api<Agent[]>("/agents");
      if (revision !== refreshRevision.current) return;
      if (first?.name) rememberAgentName(first.name);
      if (quiet) {
        // The same agent updates in place; a different one switches over as before.
        if ((first?.key ?? "") !== agentKey.current) return refreshAgent();
        if (first) setAgent(first);
        return;
      }
      if (agentKey.current !== (first?.key ?? "")) {
        const hadAgent = Boolean(agentKey.current);
        setBusy(false);
        setEditingPet(false);
        setRoutines([]);
        setRoutinesLoaded(false);
        setRoutinesProblem("");
        setRunningRoutineRuns([]);
        setSettledRoutineState(EMPTY_SETTLED_RUNS);
        setUnreadFailedRoutineRuns(0);
        setHeartbeatPulsing(false);
        setRegularChatsState(EMPTY_REGULAR_CHATS);
        setRegularChatsLoaded(false);
        setRegularChatsLoading(false);
        setRegularChatsProblem("");
        setRegularChatQuery("");
        if (hadAgent) setPage({ name: "chat" });
      }
      setAgent(first ?? null);
      setResourceRevision((revision) => revision + 1);
      if (!first) setLoading(false);
    } catch (e) {
      if (!quiet && revision === refreshRevision.current) {
        setError(e);
        setLoading(false);
      }
    }
  }
  const refreshWorkThreads = useCallback(async () => {
    try {
      const [threads, machines] = await Promise.all([
        listWorkThreads(),
        listWorkMachines().catch(() => null),
      ]);
      setWorkThreads(threads);
      if (machines) setWorkMachinesCount(machines.length);
      setTasksLoaded(true);
      setTasksProblem("");
    } catch (error) {
      // Once the list has loaded, polling errors are ignored so chat stays uninterrupted.
      setTasksProblem(error);
    }
  }, []);

  const refreshRoutines = useCallback(async (targetKey?: string, resetSettled = false) => {
    const activeKey = targetKey ?? currentAgentKey.current;
    if (!activeKey) return;
    try {
      const [routineList, runningPage, settledPage] = await Promise.all([
        listRoutines(activeKey),
        listRoutineRuns(activeKey, { bucket: "running", limit: 50 }),
        listRoutineRuns(activeKey, { bucket: "settled", limit: 25 }),
      ]);
      if (currentAgentKey.current !== activeKey) return;
      setRoutines(routineList.items);
      setRoutineHostTimezone(routineList.host_timezone);
      setRunningRoutineRuns(runningPage.items);
      setSettledRoutineState((prev) => mergeSettledRunsRefresh(prev, settledPage, resetSettled));
      setUnreadFailedRoutineRuns(settledPage.unread_failed_count);
      setRoutinesLoaded(true);
      setRoutinesProblem("");
    } catch (error) {
      // Once routines have loaded, polling errors are ignored so chat stays uninterrupted.
      if (currentAgentKey.current === activeKey) setRoutinesProblem(error);
    }
  }, []);

  const refreshRegularChats = useCallback(async (targetKey?: string, queryOverride?: string) => {
    const activeKey = targetKey ?? currentAgentKey.current;
    if (!activeKey) return;
    const activeQuery = queryOverride ?? regularChatQueryRef.current;
    const reqId = ++regularChatRequestSeq.current;
    setRegularChatsLoading(true);
    try {
      const pageData = await listRegularChats(activeKey, {
        q: activeQuery,
        limit: REGULAR_CHAT_PAGE_SIZE,
      });
      if (currentAgentKey.current !== activeKey || reqId !== regularChatRequestSeq.current) return;
      setRegularChatsState({
        items: pageData.items,
        total: pageData.total,
        hasMore: pageData.has_more,
        nextCursor: pageData.next_cursor,
      });
      setRegularChatsLoaded(true);
      setRegularChatsProblem("");
    } catch (error) {
      if (currentAgentKey.current === activeKey && reqId === regularChatRequestSeq.current) {
        setRegularChatsProblem(error);
      }
    } finally {
      if (currentAgentKey.current === activeKey && reqId === regularChatRequestSeq.current) {
        setRegularChatsLoading(false);
      }
    }
  }, []);

  const loadMoreRegularChats = useCallback(async () => {
    const activeKey = currentAgentKey.current;
    const cursor = regularChatsState.nextCursor;
    if (!activeKey || !cursor || loadingMoreRegularChats) return;
    setLoadingMoreRegularChats(true);
    try {
      const pageData = await listRegularChats(activeKey, {
        q: regularChatQueryRef.current,
        limit: REGULAR_CHAT_PAGE_SIZE,
        cursor,
      });
      if (currentAgentKey.current !== activeKey) return;
      setRegularChatsState((prev) => appendRegularChatsPage(prev, pageData));
    } catch {
      // Ignore transient pagination errors.
    } finally {
      setLoadingMoreRegularChats(false);
    }
  }, [regularChatsState.nextCursor, loadingMoreRegularChats]);

  // Changes made elsewhere show up when the person comes back to Kadan, without
  // loading states, and failures keep what is already on screen.
  useReloadOnReturn(() => Promise.all([
    refreshAgent(true),
    refreshStatus(true),
    refreshWorkThreads(),
    refreshRoutines(),
    ...(regularChatsLoaded || sidebarMode === "chats" || page.name === "regular-chat"
      ? [refreshRegularChats()]
      : []),
  ]));

  const loadMoreSettledRuns = useCallback(async () => {
    const activeKey = currentAgentKey.current;
    const cursor = settledRoutineState.nextCursor;
    if (!activeKey || !cursor || loadingMoreSettledRuns) return;
    setLoadingMoreSettledRuns(true);
    try {
      const pageData = await listRoutineRuns(activeKey, {
        bucket: "settled",
        limit: 25,
        cursor,
      });
      if (currentAgentKey.current !== activeKey) return;
      setSettledRoutineState((prev) => appendSettledRunsPage(prev, pageData));
      setUnreadFailedRoutineRuns(pageData.unread_failed_count);
    } catch {
      // Ignore transient pagination errors.
    } finally {
      setLoadingMoreSettledRuns(false);
    }
  }, [settledRoutineState.nextCursor, loadingMoreSettledRuns]);

  useEffect(() => {
    if (serverConnectionRef.current.state === "connected") {
      void refreshAgent();
      void refreshStatus();
    }
    void refreshWorkThreads();
    const statusTimer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      if (serverConnectionRef.current.state === "connected") {
        void refreshStatus();
      }
    }, 30000);
    const workTimer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void refreshWorkThreads();
    }, 5000);
    // A Settings link is followed once; the address does not keep pointing at it.
    const clearSettingsHash = () => {
      if (typeof window !== "undefined" && parseSettingsHash(window.location?.hash ?? "")) {
        window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
      }
    };
    clearSettingsHash();
    const onHashChange = () => {
      const hash = typeof window !== "undefined" ? window.location?.hash ?? "" : "";
      const hashThread = parseWorkHash(hash);
      const settingsLink = parseSettingsHash(hash);
      if (hashThread) {
        setMenu(false);
        transition(() => setPage({ name: "work-thread", threadId: hashThread }));
      } else if (settingsLink) {
        clearSettingsHash();
        setMenu(false);
        transition(() => setPage({ name: "settings", section: settingsLink.section, linked: true }));
      }
    };
    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("hashchange", onHashChange);
    }
    return () => {
      clearInterval(statusTimer);
      clearInterval(workTimer);
      if (typeof window !== "undefined" && typeof window.removeEventListener === "function") {
        window.removeEventListener("hashchange", onHashChange);
      }
    };
  }, [refreshWorkThreads]);
  const prevServerState = useRef(serverConnection.state);
  useEffect(() => {
    const previous = prevServerState.current;
    if (previous === serverConnection.state) return;
    prevServerState.current = serverConnection.state;
    if (serverConnection.state === "connected") {
      void refreshAgent();
      void refreshStatus();
      void refreshWorkThreads();
    } else {
      setAgent(null);
      setSelection(null);
      setChain(null);
      setResourceOwner("");
      setStatus(null);
      setLoading(false);
      void refreshWorkThreads();
    }
  }, [serverConnection.state, refreshWorkThreads]);
  useEffect(() => {
    ++petSelectionRevision.current;
    pendingPetSelection.current = 0;
    setPetError(null);
  }, [key]);
  useEffect(() => {
    if (!key) return;
    let current = true;
    void refreshPetSelection(key, () => current, true).catch(() => {});
    return () => { current = false; };
  }, [key, selectedMachineId, refreshPetSelection, petRetry]);

  useEffect(() => {
    if (!key) return;
    void refreshRoutines(key);
    const pollMs =
      runningRoutineRuns.length > 0 || page.name === "routine-run"
        ? 4000
        : sidebarMode === "routines" || page.name === "routine"
          ? 15000
          : 30000;
    const timer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void refreshRoutines(key);
    }, pollMs);
    return () => clearInterval(timer);
  }, [key, selectedMachineId, refreshRoutines, sidebarMode, page.name, runningRoutineRuns.length]);

  useEffect(() => {
    if (!key) return;
    if (sidebarMode !== "chats" && page.name !== "regular-chat") return;
    const trimmed = regularChatQuery.trim();
    if (!trimmed) {
      void refreshRegularChats(key, "");
      return;
    }
    const timer = setTimeout(() => {
      void refreshRegularChats(key, regularChatQuery);
    }, 180);
    return () => clearTimeout(timer);
  }, [key, selectedMachineId, sidebarMode, page.name, regularChatQuery, refreshRegularChats]);

  useEffect(() => {
    if (!key || page.name === "chat") return;
    let cancelled = false;
    let revision = 0;
    let followUp: ReturnType<typeof setTimeout>;
    const pollHeartbeat = async () => {
      try {
        const request = ++revision;
        const state = await getHeartbeatState(key);
        if (!cancelled && request === revision && currentAgentKey.current === key) {
          setHeartbeat(state);
          setHeartbeatPulsing(Boolean(state.pulsing));
        }
      } catch {
        // Ignore transient heartbeat polling errors.
      }
    };
    requestHeartbeat.current = () => {
      clearTimeout(followUp);
      followUp = setTimeout(() => void pollHeartbeat(), 500);
    };
    void pollHeartbeat();
    const timer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void pollHeartbeat();
    }, 5000);
    return () => {
      cancelled = true;
      clearTimeout(followUp);
      requestHeartbeat.current = () => {};
      clearInterval(timer);
    };
  }, [key, page.name]);
  // Resolve the agent's single persistent thread, creating it if none exists yet.
  useEffect(() => {
    if (!key) return;
    let current = true;
    const revision = refreshRevision.current;
    const isCurrent = () => current && revision === refreshRevision.current;
    setLoading(true);
    api<ConversationSummary[]>(`${agentPath(key)}/conversations`)
      .then(async (rows) => {
        if (!isCurrent()) return;
        const preferred = selectedRef.current?.owner === key ? selectedRef.current.id : null;
        let id = pickConversation(rows, preferred);
        if (!id) {
          const created = await api<Resource>(`${agentPath(key)}/conversations`, {}, "POST");
          if (!isCurrent()) return;
          id = created.id;
        }
        setSelection((value) => value?.owner === key && value.id === id ? value : { owner: key, id });
      })
      .catch((e) => {
        if (isCurrent()) {
          setError(e);
          setLoading(false);
        }
      });
    return () => {
      current = false;
    };
  }, [key, resourceRevision]);
  useEffect(() => {
    if (!key || !selectedId) return;
    let current = true;
    const revision = refreshRevision.current;
    const isCurrent = () => current && revision === refreshRevision.current && currentAgentKey.current === key;
    setLoading(true);
    api<Resource>(`${agentPath(key)}/resources/${encodeURIComponent(selectedId)}`)
      .then((conversation) => {
        if (!isCurrent()) return;
        setChain((current) => current?.agent_key === key && current.id === conversation.id
          ? latestConversation(current, conversation) : conversation);
        setResourceOwner(key);
      })
      .catch((e) => {
        if (isCurrent()) setError(e);
      })
      .finally(() => {
        if (isCurrent()) setLoading(false);
      });
    return () => {
      current = false;
    };
  }, [key, selectedId, resourceRevision]);

  function updateChain(value: Resource) {
    if (agentKey.current !== key) return;
    setChain((current) => current ? latestConversation(current, value) : current);
  }
  function show(next: Page, opts?: { fromPopState?: boolean }) {
    setMenu(false);
    if (next.name !== "work-new") setHelpDraft(null);
    if (!opts?.fromPopState && typeof window !== "undefined" && window.history?.pushState) {
      const currentHash = window.location?.hash ?? "";
      window.history.pushState({ kadanPage: next }, "", window.location.pathname + window.location.search + currentHash);
    }
    transition(() => setPage(next));
  }
  useEffect(() => {
    if (typeof window === "undefined") return;
    const onPopState = (event: PopStateEvent) => {
      if (menu) {
        setMenu(false);
        return;
      }
      const saved = event.state?.kadanPage as Page | undefined;
      if (saved && typeof saved === "object" && "name" in saved) {
        setMenu(false);
        transition(() => setPage(saved));
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [menu]);
  useEffect(() => {
    setHelpHandler((request: HelpRequest) => {
      void (async () => {
        let logs: string[] = [];
        if (desktopMode) {
          try {
            logs = (await getHostLogs()).slice(-40).map((entry) => `[${entry.service}] ${entry.line}`);
          } catch {
            // The task still opens with the problem quoted; the agent can ask for the logs.
          }
        }
        const text = helpTaskPrompt(request, logs);
        setHelpDraft((previous) => ({ id: (previous?.id ?? 0) + 1, text }));
        setMenu(false);
        transition(() => setPage({ name: "work-new", mode: "work" }));
      })();
    });
    return () => setHelpHandler(null);
  }, [desktopMode]);
  function openSettings(section: SettingsSectionId, view?: AgentSettingsView) {
    setAgentSettingsView(view ?? null);
    show({ name: "settings", section, linked: true });
  }
  function agentDeleted() {
    setAgent(null);
    setPets({});
    setSelection(null);
    setChain(null);
    setResourceOwner("");
    setRoutines([]);
    setRunningRoutineRuns([]);
    setSettledRoutineState(EMPTY_SETTLED_RUNS);
    setUnreadFailedRoutineRuns(0);
    setHeartbeatPulsing(false);
    setRegularChatsState(EMPTY_REGULAR_CHATS);
    setRegularChatsLoaded(false);
    setRegularChatsLoading(false);
    setRegularChatsProblem("");
    setRegularChatQuery("");
    setAgentSettingsView(null);
    setPage({ name: "chat" });
    void refreshAgent();
  }
  const agentSettings: AgentSettings = {
    agent,
    profile,
    selectedPet: pets[key] ?? null,
    petScopeKey: `${activeApiTargetKey}:${key}`,
    view: agentSettingsView,
    onViewShown: () => setAgentSettingsView(null),
    onAgentUpdated: (saved) => setAgent((current) => current?.key === saved.key ? { ...current, name: saved.name } : current),
    onAgentDeleted: agentDeleted,
    onProfileSaved: setProfile,
    onSelectAgentPet: selectEditedPet,
    onRefreshAgentPet: refreshEditedPet,
    onEditUserPet: () => setEditingUserPet(true),
  };
  function restoreFocus() {
    if (mobile && !menu) openNavigation.current?.focus();
  }
  const disabled = busy || loading;
  const hue = key ? agentHue(key) : 252;
  const creationMode = page.name === "work-new" ? (page.mode ?? "work") : "work";
  const creationModeToggle = (
    <div className="choice new-mode-choice" role="tablist" aria-label="When should it run?">
      <button
        type="button"
        role="tab"
        aria-selected={creationMode === "work"}
        className={creationMode === "work" ? "selected" : ""}
        onClick={() => show({ name: "work-new", mode: "work" })}
      >
        Do it now
      </button>
      <button
        type="button"
        role="tab"
        aria-selected={creationMode === "routine"}
        className={creationMode === "routine" ? "selected" : ""}
        onClick={() => show({ name: "work-new", mode: "routine" })}
      >
        Schedule it
      </button>
    </div>
  );
  return (
    <PetContext.Provider value={pets}>
    <AgentSettingsContext.Provider value={agentSettings}>
    <div className="app" style={{ "--agent-h": hue } as React.CSSProperties}>
      <a className="skip-link" href="#main" inert={mobile && menu}>
        Skip to content
      </a>
      {menu && (
        <button
          className="scrim"
          tabIndex={-1}
          aria-label="Close menu"
          onClick={() => setMenu(false)}
        />
      )}
      <aside
        id="navigation"
        ref={navigation}
        role={mobile && menu ? "dialog" : undefined}
        aria-modal={mobile && menu ? true : undefined}
        onKeyDown={(event) => {
          if (!mobile || !menu) return;
          if (event.key === "Escape") {
            event.preventDefault();
            setMenu(false);
          } else if (event.key === "Tab") {
            const controls = navigation.current?.querySelectorAll<HTMLElement>(
              'button:not(:disabled), select:not(:disabled), a[href]',
            );
            const first = controls?.[0];
            const last = controls?.[controls.length - 1];
            if (event.shiftKey && document.activeElement === first) {
              event.preventDefault();
              last?.focus();
            } else if (!event.shiftKey && document.activeElement === last) {
              event.preventDefault();
              first?.focus();
            }
          }
        }}
        className={`sidebar ${menu ? "is-open" : ""} ${sidebarHidden ? "is-collapsed" : ""}`}
        aria-label="Navigation"
        aria-hidden={sidebarHidden ? true : undefined}
        inert={sidebarHidden ? true : (mobile && !menu)}
      >
        <Sidebar
          onCollapse={toggleLeftCollapsed}
          busy={busy}
          onEditPet={() => setEditingPet(true)}
          agent={agent}
          profile={profile}
          onProfile={() => setEditingProfile(true)}
          groupChat={groupChat.summary}
          groupChatUnread={groupChat.unread}
          chatUnread={chatUnread}
          navPreviews={navPreviews}
          directChats={directChats.chats}
          directUnread={directChats.unread}
          onOpenDirect={(participantId) => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            show({ name: "direct", participantId });
          }}
          page={page}
          status={status}
          closeRef={closeNavigation}
          onClose={() => setMenu(false)}
          onRetry={() => {
            serverConnection.retry();
            void refreshAgent();
            void refreshStatus();
            void refreshWorkThreads();
            void refreshRoutines(undefined, true);
            if (sidebarMode === "chats" || page.name === "regular-chat" || regularChatsLoaded) {
              void refreshRegularChats();
            }
          }}
          onOpenSettings={(section, view) => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            openSettings(section, view);
          }}
          onPage={(name) => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            if (
              name === "chat" ||
              name === "group-chat" ||
              name === "space" ||
              name === "sites" ||
              name === "plugins" ||
              name === "settings"
            ) {
              show({ name });
            }
          }}
          workThreads={workThreads}
          tasksLoaded={tasksLoaded}
          tasksProblem={tasksProblem}
          workMachinesCount={workMachinesCount}
          onOpenWorkThread={(threadId) => {
            if (typeof window !== "undefined") {
              window.history?.replaceState?.(null, "", `#work/${threadId}`);
            }
            show({ name: "work-thread", threadId });
          }}
          onNewWorkThread={(initialMode) => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            setHelpDraft(null);
            setSidebarMode(initialMode === "routine" ? "routines" : "threads");
            show({ name: "work-new", mode: initialMode ?? "work" });
          }}
          onSettleWorkThread={(threadId) => {
            void organizeWorkThread(threadId, { action: "settle" })
              .then(() => refreshWorkThreads())
              .catch(() => {});
          }}
          onUnsettleWorkThread={(threadId) => {
            void organizeWorkThread(threadId, { action: "unsettle" })
              .then(() => refreshWorkThreads())
              .catch(() => {});
          }}
          onWakeWorkThread={(threadId) => {
            void organizeWorkThread(threadId, { action: "default" })
              .then(() => refreshWorkThreads())
              .catch(() => {});
          }}
          sidebarMode={sidebarMode}
          onSidebarModeChange={setSidebarMode}
          routines={routines}
          routinesLoaded={routinesLoaded}
          routinesProblem={routinesProblem}
          routineHostTimezone={routineHostTimezone}
          runningRoutineRuns={runningRoutineRuns}
          settledRoutineRuns={settledRoutineState.items}
          settledRoutineRunsTotal={settledRoutineState.total}
          settledRoutineRunsHasMore={settledRoutineState.hasMore}
          loadingMoreSettledRuns={loadingMoreSettledRuns}
          unreadFailedRoutineRuns={unreadFailedRoutineRuns}
          heartbeatPulsing={heartbeatPulsing}
          onOpenRoutine={(routineId) => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            setSidebarMode("routines");
            show({ name: "routine", routineId });
          }}
          onOpenRoutineRun={(runId) => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            setSidebarMode("routines");
            show({ name: "routine-run", runId });
          }}
          onLoadMoreSettledRuns={() => void loadMoreSettledRuns()}
          regularChats={regularChatsState.items}
          regularChatsLoaded={regularChatsLoaded}
          regularChatsLoading={regularChatsLoading}
          regularChatsHasMore={regularChatsState.hasMore}
          loadingMoreRegularChats={loadingMoreRegularChats}
          regularChatsProblem={regularChatsProblem}
          regularChatQuery={regularChatQuery}
          onRegularChatQueryChange={setRegularChatQuery}
          onOpenRegularChat={(threadId) => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            setSidebarMode("chats");
            if (page.name !== "regular-chat" || page.threadId !== threadId) {
              setRegularChatInstance((n) => n + 1);
            }
            show({ name: "regular-chat", threadId });
          }}
          onNewRegularChat={() => {
            if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
              window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
            }
            setSidebarMode("chats");
            setRegularChatInstance((n) => n + 1);
            show({ name: "regular-chat", threadId: null });
          }}
          onRenameRegularChat={async (thread, nextTitle) => {
            if (!key) return;
            const updated = await renameRegularChat(key, thread.id, nextTitle, thread.version);
            setRegularChatsState((prev) => ({
              ...prev,
              items: upsertRegularChat(prev.items, updated),
            }));
          }}
          onDeleteRegularChat={async (thread) => {
            if (!key) return;
            await deleteRegularChat(key, thread.id, thread.version);
            setRegularChatsState((prev) => ({
              ...prev,
              items: removeRegularChat(prev.items, thread.id),
              total: Math.max(0, prev.total - 1),
            }));
            if (page.name === "regular-chat" && page.threadId === thread.id) {
              setRegularChatInstance((n) => n + 1);
              show({ name: "regular-chat", threadId: null });
            }
          }}
          onLoadMoreRegularChats={() => void loadMoreRegularChats()}
          desktopHost={desktopHost}
          onServerSettings={desktopMode ? () => { setMenu(false); setServerSettingsOpen(true); } : undefined}
          serverConnection={agentDisconnected ? serverConnection : undefined}
          rememberedAgentName={readRememberedAgentName()}
          networkAgents={visibleNetworkAgents}
          activeMachineId={selectedMachineId}
          thisMachineId={serverConnection.machineId}
          localAgentEnabled={localAgentEnabled}
          onOpenNetworkAgent={(machineId) => {
            selectNetworkMachine(machineId);
            const matched = visibleNetworkAgents.find((a) => a.machine_id === machineId);
            const isOfflineRemote = Boolean(
              matched && !matched.online && machineId !== serverConnection.machineId,
            );
            if (isOfflineRemote) {
              setError("");
              show({ name: "network-chat", machineId });
            } else {
              show({ name: "chat" });
              void refreshAgent();
              void refreshStatus();
            }
          }}
        />
      </aside>
      <main id="main" tabIndex={-1} inert={mobile && menu}>
        <button
          className="icon mobile-only mobile-menu"
          aria-label="Open menu" title="Open menu"
          ref={openNavigation}
          aria-expanded={menu}
          aria-controls="navigation"
          onClick={() => setMenu(true)}
        >
          <Menu size={20} />
        </button>
        {!mobile && leftCollapsed && !settingsTakeover && (
          <button
            type="button"
            className="icon rail-expand-btn rail-expand-left"
            aria-label="Show sidebar"
            title="Show sidebar"
            onClick={toggleLeftCollapsed}
          >
            <PanelLeftOpen size={16} aria-hidden="true" />
          </button>
        )}
        {updateNotice && (
          <Notice>{updateNotice}</Notice>
        )}
        {key && page.name !== "network-chat" && (
          <ProblemMessage error={error} onRetry={() => void refreshAgent()} retrying={disabled}
            actions={canSwitchComputer && <button type="button" onClick={() => setServerSettingsOpen(true)}>Connection settings</button>} />
        )}
        {petError?.key === key && (
          <ProblemMessage error={petError.error} about={{ item: "pet" }}
            onRetry={() => setPetRetry((revision) => revision + 1)} />
        )}
        {page.name === "work-thread" || (page.name === "work-new" && creationMode === "work") ? (
          <WorkThreadView
            key={page.name === "work-thread" ? page.threadId : `work-new:${helpDraft?.id ?? 0}`}
            threadId={page.name === "work-thread" ? page.threadId : null}
            initialDraft={page.name === "work-new" ? helpDraft?.text : undefined}
            newThreadHeader={page.name === "work-new" ? creationModeToggle : undefined}
            serverConnectionState={serverConnection.state}
            agentName={agent?.name || key || readRememberedAgentName()}
            participantNames={
              groupChat.summary
                ? Object.fromEntries(
                    groupChat.summary.participants.map((p) => [p.id, p.display_name]),
                  )
                : undefined
            }
            onThreadCreated={(threadId) => {
              setHelpDraft(null);
              window.history.replaceState(null, "", `#work/${threadId}`);
              show({ name: "work-thread", threadId });
            }}
            onOpenThread={(nextThreadId) => {
              window.history.replaceState(null, "", `#work/${nextThreadId}`);
              show({ name: "work-thread", threadId: nextThreadId });
            }}
            onOpenSettings={(section) => {
              if (window.location.hash.startsWith("#work/")) {
                window.history.replaceState(null, "", window.location.pathname + window.location.search);
              }
              openSettings(section);
            }}
            onStartNew={() => {
              if (window.location.hash.startsWith("#work/")) {
                window.history.replaceState(null, "", window.location.pathname + window.location.search);
              }
              setHelpDraft(null);
              show({ name: "work-new" });
            }}
            onChanged={() => void refreshWorkThreads()}
            onDeleted={() => {
              void refreshWorkThreads();
              if (window.location.hash.startsWith("#work/")) {
                window.history.replaceState(null, "", window.location.pathname + window.location.search);
              }
              setHelpDraft(null);
              show({ name: "work-new" });
            }}
          />
        ) : page.name === "network-chat" ? (
          (() => {
            const targetAgent = visibleNetworkAgents.find((a) => a.machine_id === page.machineId);
            if (!targetAgent) {
              return <Loading fill>Loading agent…</Loading>;
            }
            if (targetAgent.online) {
              return (
                <NetworkAgentChat
                  key={targetAgent.machine_id}
                  agent={targetAgent}
                  onOpenLiveChat={() => {
                    selectNetworkMachine(targetAgent.machine_id);
                    show({ name: "chat" });
                    void refreshAgent();
                    void refreshStatus();
                  }}
                />
              );
            }
            return (
              <NetworkAgentChat
                key={targetAgent.machine_id}
                agent={targetAgent}
              />
            );
          })()
        ) : page.name === "settings" ? (
          <SettingsPage
            desktopMode={desktopMode}
            desktopHost={desktopHost}
            status={status}
            section={page.section}
            linked={page.linked}
            networkAgents={visibleNetworkAgents}
            selectedMachineId={selectedMachineId}
            onSelectMachine={selectNetworkMachine}
            profile={profile}
            onProfile={() => setEditingProfile(true)}
            onSection={(section) => show({ name: "settings", section, returnToGroupChat: page.returnToGroupChat })}
            onClose={() => show(lastNonSettingsPage.current)}
            onBackToGroupChat={page.returnToGroupChat ? () => show({ name: "group-chat", openDrawer: true }) : undefined}
            onOpenServerSettings={canSwitchComputer ? () => setServerSettingsOpen(true) : undefined}
            onServerConnected={canSwitchComputer ? (nextHost) => {
              setDesktopHost(nextHost);
              setAgent(null);
              setChain(null);
              setError("");
              void refreshAgent();
              void refreshStatus();
            } : undefined}
            onOpenChats={() => {
              if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
                window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
              }
              setRegularChatQuery("");
              setSidebarMode("chats");
              setRegularChatInstance((n) => n + 1);
              show({ name: "regular-chat", threadId: null });
            }}
            onOpenSpace={() => {
              if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
                window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
              }
              show({ name: "space" });
            }}
            onOpenSites={() => {
              if (typeof window !== "undefined" && window.location?.hash?.startsWith("#work/")) {
                window.history?.replaceState?.(null, "", window.location.pathname + window.location.search);
              }
              setSitesPreviewOverride(null);
              show({ name: "sites" });
            }}
            onChanged={() => {
              void refreshWorkThreads();
              void refreshNetworkAgents();
            }}
          />
        ) : agentDisconnected && !key ? (
          <div className="center-stage">
            <Pet sheet={agentPet("kadan")} state="waiting" size={144} look grounded className="hero-pet" />
            <h2>
              {serverConnection.state === "auth_required"
                ? "Sign in to connect"
                : "Not connected"}
            </h2>
            <p className="center-hint">
              Your coding tools on this computer still work while Kadan isn't connected.
            </p>
            <div className="center-stage-actions">
              {serverConnection.state === "auth_required" ? (
                <button className="primary" onClick={() => serverConnection.openSignIn()}>
                  Sign in
                </button>
              ) : (
                <button
                  className="primary"
                  onClick={() => {
                    serverConnection.retry();
                    void refreshAgent();
                    void refreshStatus();
                  }}
                >
                  Try again
                </button>
              )}
              <button
                type="button"
                className="button"
                onClick={() => show({ name: "work-new", mode: "work" })}
              >
                Open Tasks
              </button>
            </div>
            {canSwitchComputer && (
              <button
                type="button"
                className="text-link"
                onClick={() =>
                  desktopMode && serverConnection.mode === "host"
                    ? openSettings("advanced")
                    : setServerSettingsOpen(true)
                }
              >
                {desktopMode && serverConnection.mode === "host" ? "Open Advanced settings" : "Change computer"}
              </button>
            )}
            <ProblemDetails detail={serverConnection.detail} />
          </div>
        ) : loading && !key ? (
          <Loading fill>Loading agent…</Loading>
        ) : !key ? (
          <div className="center-stage">
            <Pet sheet={agentPet("kadan")} state="waiting" size={144} look grounded className="hero-pet" />
            <h2>{hasProblem(error) ? describeProblem(error).message : "Setting up your agent"}</h2>
            {!hasProblem(error) && <p className="center-hint">Connecting…</p>}
            <button className="primary" onClick={() => void refreshAgent()}>
              Try again
            </button>
            {hasProblem(error) && canSwitchComputer && (
              <button className="text-link" onClick={() => setServerSettingsOpen(true)}>
                Connection settings
              </button>
            )}
            {hasProblem(error) && <ProblemDetails detail={describeProblem(error).detail} message={describeProblem(error).message} />}
          </div>
        ) : page.name === "regular-chat" ? (
          <RegularChatView
            key={`regular-chat:${selectedMachineId ?? key}:${regularChatInstance}`}
            agentKey={key}
            threadId={page.threadId ?? null}
            status={status}
            initialThread={
              page.threadId
                ? regularChatsState.items.find((item) => item.id === page.threadId) ?? null
                : null
            }
            onThreadCreated={(created) => {
              setRegularChatsState((prev) => ({
                ...prev,
                items: upsertRegularChat(prev.items, created),
                total: prev.total + 1,
              }));
              setRegularChatsLoaded(true);
              setPage({ name: "regular-chat", threadId: created.id });
            }}
            onThreadUpdated={(updated) => {
              setRegularChatsState((prev) => ({
                ...prev,
                items:
                  prev.items.some((item) => item.id === updated.id) ||
                  !regularChatQueryRef.current.trim()
                    ? upsertRegularChat(prev.items, updated)
                    : prev.items,
              }));
            }}
            onThreadDeleted={(deletedId) => {
              setRegularChatsState((prev) => ({
                ...prev,
                items: removeRegularChat(prev.items, deletedId),
                total: Math.max(0, prev.total - 1),
              }));
              setRegularChatInstance((n) => n + 1);
              show({ name: "regular-chat", threadId: null });
            }}
            onNewChat={() => {
              setSidebarMode("chats");
              setRegularChatInstance((n) => n + 1);
              show({ name: "regular-chat", threadId: null });
            }}
            onOpenSettings={openSettings}
          />
        ) : page.name === "direct" ? (
          <DirectChat
            key={page.participantId}
            participantId={page.participantId}
            agentKey={key}
            status={status}
            heartbeat={heartbeat?.agent_key === key ? heartbeat : null}
            companionRailOpen={sidebarPetDocked}
            onReply={() => requestHeartbeat.current()}
            onSnapshot={directChats.onSnapshot}
            onOpenSettings={(section) => openSettings(section)}
          />
        ) : page.name === "group-chat" ? (
          <GroupChat agentKey={key} agentName={agent?.name || key} status={status} profile={profile}
            heartbeat={heartbeat?.agent_key === key ? heartbeat : null}
            onReply={() => requestHeartbeat.current()}
            initialDrawerOpen={Boolean(page.openDrawer)}
            onSnapshot={groupChat.onSnapshot} onEditProfile={() => setEditingProfile(true)}
            onEditAgentPet={() => setEditingPet(true)}
            onOpenSettings={(section) => openSettings(section)}
            onOpenRemoteAccess={() => show({ name: "settings", section: "remote-access", linked: true, returnToGroupChat: true })} />
        ) : page.name === "routine" ? (
          <RoutineDetailView
            key={page.routineId}
            agentKey={key}
            routineId={page.routineId}
            onOpenRun={(runId) => {
              setSidebarMode("routines");
              show({ name: "routine-run", runId });
            }}
            onChanged={() => void refreshRoutines(key)}
            onCancelled={() => {
              setSidebarMode("routines");
              show({ name: "work-new", mode: "routine" });
            }}
          />
        ) : page.name === "routine-run" ? (
          <RoutineRunView
            key={page.runId}
            agentKey={key}
            runId={page.runId}
            hostTimezone={routineHostTimezone}
            onOpenRoutine={(routineId) => {
              setSidebarMode("routines");
              show({ name: "routine", routineId });
            }}
            onOpenChat={() => show({ name: "chat" })}
            onBackToRoutines={() => {
              setSidebarMode("routines");
              show({ name: "work-new", mode: "routine" });
            }}
            onChanged={() => void refreshRoutines(key)}
            onAcknowledged={(updatedRun, unreadCount) => {
              setUnreadFailedRoutineRuns(unreadCount);
              setSettledRoutineState((prev) => ({
                ...prev,
                items: prev.items.map((item) => (item.id === updatedRun.id ? updatedRun : item)),
              }));
            }}
          />
        ) : page.name === "work-new" && creationMode === "routine" ? (
          <NewRoutineView
            key={`${key}:new-routine`}
            agentKey={key}
            agentName={agent?.name || key}
            hostTimezone={routineHostTimezone}
            headerSlot={creationModeToggle}
            firstRoutine={routinesLoaded && routines.length === 0}
            onCreated={(created) => {
              setSidebarMode("routines");
              void refreshRoutines(key);
              show({ name: "routine", routineId: created.id });
            }}
          />
        ) : page.name === "plugins" ? (
          <>
            <NetworkAgentSwitcher
              agents={visibleNetworkAgents}
              selectedMachineId={selectedMachineId}
              onSelect={selectNetworkMachine}
              label="Plugins on"
            />
            {activeRemoteOffline && activeNetworkAgent ? (
              <Notice>
                {activeNetworkAgent.computer_name} is offline. Open Kadan there to view or edit its plugins.
              </Notice>
            ) : (
              <Plugins
                key={`plugins:${selectedMachineId ?? key}`}
                agentName={activeNetworkAgent?.effective_display_name || agent?.name || key}
                onOpenSettings={openSettings}
              />
            )}
          </>
        ) : page.name === "sites" ? (
          <>
            <NetworkAgentSwitcher
              agents={visibleNetworkAgents}
              selectedMachineId={selectedMachineId}
              onSelect={selectNetworkMachine}
              label="Sites on"
            />
            {activeRemoteOffline && activeNetworkAgent ? (
              <Notice>
                {activeNetworkAgent.computer_name} is offline. Open Kadan there to view its Sites.
              </Notice>
            ) : (
              <SitesLibrary
                key={`${selectedMachineId ?? key}:${key}:${page.siteId ?? ""}`}
                agentKey={key}
                agentName={activeNetworkAgent?.effective_display_name || agent?.name || key}
                openSiteId={page.siteId}
                onAskAgentToEdit={(prompt) => {
                  setChatDraftRequest((previous) => ({
                    id: (previous?.id ?? 0) + 1,
                    text: prompt,
                  }));
                  show({ name: "chat" });
                }}
                onOpenSettings={(section) => openSettings(section)}
                onSitesChanged={(nextSites) =>
                  setSitesPreviewOverride({ scope: sitesPreviewScope, sites: nextSites })
                }
              />
            )}
          </>
        ) : page.name === "space" ? (
          <>
            <NetworkAgentSwitcher
              agents={visibleNetworkAgents}
              selectedMachineId={selectedMachineId}
              onSelect={selectNetworkMachine}
              label="Space on"
            />
            {activeRemoteOffline && activeNetworkAgent ? (
              <Notice>
                {activeNetworkAgent.computer_name} is offline. Open Kadan there to view its Space.
              </Notice>
            ) : (
              <SpaceLibrary
                key={`${selectedMachineId ?? key}:${key}:${page.itemId ?? ""}`}
                agentKey={key}
                openId={page.itemId}
              />
            )}
          </>
        ) : chain && resourceOwner === key && chain.id === selectedId ? (
          <Chat
            key={selectedMachineId ? `${selectedMachineId}:${key}:${chain.id}` : `${key}:${chain.id}`}
            agentKey={key}
            agentName={agent?.name || key}
            chain={chain}
            status={status}
            entrance="waving"
            onChange={updateChain}
            onBusy={(value) => { if (agentKey.current === key) setBusy(value); }}
            onEditPet={() => setEditingPet(true)}
            onOpenSettings={openSettings}
            onAgentName={(name) => setAgent((current) => current?.key === key && current.name !== name ? { ...current, name } : current)}
            heartbeatPulsing={heartbeatPulsing}
            onHeartbeatPulsing={setHeartbeatPulsing}
            onUnreadFailedRoutineRuns={setUnreadFailedRoutineRuns}
            blocked={loading}
            refreshStatus={refreshStatus}
            companionRailOpen={sidebarPetDocked}
            onOpenSpace={(itemId) => show({ name: "space", itemId })}
            draftRequest={chatDraftRequest}
            onDraftRequestConsumed={() => setChatDraftRequest(null)}
          />
        ) : (
          <Loading fill>Loading messages…</Loading>
        )}
      </main>
      {editingPet && agent && <PetEditor
        agentKey={key}
        agentName={agent.name}
        selected={pets[key] ?? null}
        onSelect={(id) => selectPet(key, id)}
        onRefreshSelection={refreshEditedPet}
        onClose={() => setEditingPet(false)}
      />}
      {editingProfile && <ProfileDialog
        profile={profile}
        onSaved={setProfile}
        onEditPet={() => {
          setEditingProfile(false);
          setUserPetFromProfile(true);
          setEditingUserPet(true);
        }}
        onClose={() => {
          setEditingProfile(false);
          restoreFocus();
        }}
      />}
      {editingUserPet && agent && <PetEditor
        agentKey={key}
        agentName={profile.display_name}
        title="Your pet"
        forPerson
        selected={userPetJob}
        onSelect={selectUserPet}
        onRefreshSelection={reloadProfile}
        onClose={() => {
          setEditingUserPet(false);
          if (userPetFromProfile) {
            setUserPetFromProfile(false);
            setEditingProfile(true);
          }
        }}
      />}
      {serverSettingsOpen && <ServerSettings
        onConnected={(nextHost) => {
          setDesktopHost(nextHost);
          setAgent(null);
          setChain(null);
          setError("");
          void refreshAgent();
          void refreshStatus();
        }}
        onClose={() => { setServerSettingsOpen(false); restoreFocus(); }}
      />}
    </div>
    </AgentSettingsContext.Provider>
    </PetContext.Provider>
  );
}
