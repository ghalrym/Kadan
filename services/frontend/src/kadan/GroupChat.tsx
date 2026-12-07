import type { AgentHeartbeatView } from "./routines";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import {
  ArrowDown,
  AtSign,
  Check,
  CheckCircle2,
  Circle,
  CornerUpLeft,
  Copy,
  KeyRound,
  MoreHorizontal,
  PawPrint,
  Pause,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Settings,
  ShieldOff,
  UserRound,
  Users,
  X,
} from "lucide-react";
import { api } from "./api";
import ConfirmDialog from "./ConfirmDialog";
import {
  CHATGPT_DOT_WAKEUP_PROMPT,
  CHATGPT_SETUP_STEPS,
  CHATGPT_WAKEUP_MESSAGE,
  applyMention,
  filterMentionCandidates,
  findActiveMention,
  formatLastSeen,
  groupChatRows,
  isAwaitingReply,
  isParticipantActive,
  messageSnippet,
  participantProblem,
  participantStatusBadge,
  pluginReadinessSummary,
  replyHint,
  replyTargets,
  resolveTaggedParticipantIds,
  turnCapNotice,
  TURN_PAUSED,
  type ActiveMention,
  type ChatGptPluginReadiness,
  type GroupChatCreateParticipantResponse,
  type GroupChatMessage,
  type GroupChatParticipant,
  type GroupChatSnapshot,
  type GroupChatUpdateParticipantResponse,
  type GroupChatUserMessageResponse,
} from "./groupChat";
import Markdown from "./Markdown";
import ProblemMessage, { ProblemDetails } from "./ProblemMessage";
import { retryable } from "./problem";
import { Notice, StatusPill } from "./ui";
import { readinessStatus } from "./agentRuns";
import ChatComposer, { useUndoDiscard } from "./ChatComposer";
import ChatStatusLine from "./ChatStatusLine";
import type { SettingsSectionId } from "./settings/sections";
import { busyLabel } from "./confirmLabels";
import { usePopover } from "./popover";
import { useMood } from "./Pet.tsx";
import { ParticipantAvatar, UserAvatar } from "./PetAvatar";
import { useAgentPet, usePetRefJob } from "./PetContext";
import PetEditor from "./PetEditor";
import { USER_SEED, type PetRef, type UserProfile } from "./profile";
import { agentHue } from "./pet";
import type { Status } from "./types";
import { randomUuid } from "./uuid";
import Dialog from "./Dialog";

const CHATGPT_STEP_TITLES = ["Open ChatGPT", "Paste Kadan's address", "Sign in to Kadan", "Send the setup message"];

interface Props {
  agentKey: string;
  agentName: string;
  status: Status | null;
  profile: UserProfile;
  /** Open the People & agents drawer immediately (e.g. returning from Remote access setup). */
  initialDrawerOpen?: boolean;
  /** Every snapshot shown here; the sidebar uses it for members and unread state. */
  heartbeat?: AgentHeartbeatView | null;
  onReply?: () => void;
  onSnapshot?: (snapshot: GroupChatSnapshot) => void;
  onEditProfile: () => void;
  onEditAgentPet: () => void;
  /** Open Settings → Remote access so the user can finish Tailscale / Funnel setup. */
  onOpenRemoteAccess?: () => void;
  /** Opens a Settings section from the composer's readiness strip (e.g. AI models). */
  onOpenSettings?: (section: SettingsSectionId) => void;
  /** Set for a private 1-on-1 chat with this external agent instead of the shared room. */
  directParticipantId?: string;
}

const DRAFT_KEY = "kadan:group-chat:draft";
const OUTBOX_KEY = "kadan:group-chat:pending";
const POLL_MS = 2000;
const NEAR_LATEST = 80;

interface PendingGroupChatMessage {
  client_request_id: string;
  content: string;
  handoff_to_participant_ids: string[];
  reply_to_message_id?: string | null;
}

interface OneTimeCredential {
  participantName: string;
  handle: string;
  mcpUrl: string;
  bearerToken: string;
  rotated: boolean;
}

function readPendingOutbox(key: string): PendingGroupChatMessage | null {
  try {
    const raw = sessionStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<PendingGroupChatMessage>;
    if (
      typeof parsed.client_request_id === "string" &&
      typeof parsed.content === "string" &&
      Array.isArray(parsed.handoff_to_participant_ids)
    ) {
      return {
        client_request_id: parsed.client_request_id,
        content: parsed.content,
        handoff_to_participant_ids: parsed.handoff_to_participant_ids.filter(
          (id): id is string => typeof id === "string",
        ),
        reply_to_message_id:
          typeof parsed.reply_to_message_id === "string" ? parsed.reply_to_message_id : null,
      };
    }
  } catch {
    // Ignore invalid stored state.
  }
  return null;
}

function formatMessageTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}

function formatFullTime(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleString();
}

export default function GroupChat({
  agentKey,
  status,
  profile,
  initialDrawerOpen = false,
  heartbeat,
  onReply,
  onSnapshot,
  onEditProfile,
  onEditAgentPet,
  onOpenRemoteAccess,
  onOpenSettings,
  directParticipantId,
}: Props) {
  const direct = !!directParticipantId;
  const storageScope = direct ? `:direct:${directParticipantId}` : "";
  const draftKey = DRAFT_KEY + storageScope;
  const outboxKey = OUTBOX_KEY + storageScope;
  const basePath = direct ? `/group-chat/direct/${encodeURIComponent(directParticipantId)}` : "/group-chat";
  const petSheet = useAgentPet(agentKey);
  const [snapshot, setSnapshot] = useState<GroupChatSnapshot | null>(null);
  const [messages, setMessages] = useState<GroupChatMessage[]>([]);
  const [hasOlder, setHasOlder] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [notice, setNotice] = useState("");
  const [drawerOpen, setDrawerOpen] = useState(() => initialDrawerOpen && !direct);

  const [draft, setDraft] = useState(() => {
    try {
      return sessionStorage.getItem(draftKey) || "";
    } catch {
      return "";
    }
  });
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [pendingOutbox, setPendingOutbox] = useState<PendingGroupChatMessage | null>(() =>
    readPendingOutbox(outboxKey),
  );
  const [sending, setSending] = useState(false);

  // @mention autocomplete state
  const [mention, setMention] = useState<ActiveMention | null>(null);
  const [mentionIndex, setMentionIndex] = useState(0);
  const composerRef = useRef<HTMLTextAreaElement>(null);

  // Reading position / scroll state
  const listRef = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);
  const [away, setAway] = useState(false);

  // External agent setup / management state
  const [newName, setNewName] = useState("");
  const [newDescription, setNewDescription] = useState("");
  const [managing, setManaging] = useState(false);
  const [credential, setCredential] = useState<OneTimeCredential | null>(null);
  const [copiedField, setCopiedField] = useState<
    "url" | "token" | "chatgptUrl" | "wakeupPrompt" | null
  >(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editDescription, setEditDescription] = useState("");
  const [confirmDisconnect, setConfirmDisconnect] = useState<GroupChatParticipant | null>(null);
  const [petFor, setPetFor] = useState<GroupChatParticipant | null>(null);
  const petForJob = usePetRefJob(petFor?.pet);
  const [replyTo, setReplyTo] = useState<GroupChatMessage | null>(null);
  const [checkingReadiness, setCheckingReadiness] = useState(false);
  const [confirmNewCode, setConfirmNewCode] = useState<GroupChatParticipant | null>(null);
  const discardedMessage = useUndoDiscard<PendingGroupChatMessage>(restorePending);
  // Set when the person chose to send without asking anyone to reply.
  const [noReply, setNoReply] = useState(false);
  const [adding, setAdding] = useState(false);
  const [codeCopied, setCodeCopied] = useState(false);
  const [confirmCloseCode, setConfirmCloseCode] = useState(false);
  const [chatgptStep, setChatgptStep] = useState<number | null>(null);

  const activeRef = useRef(true);
  const storageReady = status?.tsuchi.state !== "unavailable";
  const participants = snapshot?.participants ?? [];
  const activeParticipants = participants.filter(isParticipantActive);
  const participantsById = new Map(participants.map((item) => [item.id, item]));
  const messagesById = new Map(messages.map((item) => [item.id, item]));
  const mentionHandles = new Set(participants.map((item) => item.handle.toLowerCase()));
  const directAgent = direct ? participantsById.get(directParticipantId) ?? null : null;
  const editingParticipant = editingId ? participantsById.get(editingId) ?? null : null;
  // In a private chat the agent always replies; in the room only Kadan's agent is tracked.
  const replier = direct
    ? directAgent && isParticipantActive(directAgent) ? directAgent : undefined
    : participants.find((item) => item.kind === "kadan_agent" && isParticipantActive(item));
  const replierReplying = !!replier && isAwaitingReply(messages, replier.id);
  const localPet = !direct || directAgent?.agent_key === agentKey;
  const latestReply = snapshot?.messages.findLast(message => message.sender_kind === "kadan_agent" &&
    (!message.participant_id || message.participant_id === replier?.id));
  const previousReply = useRef<{ room: string; seq: number } | null>(null);
  const roomId = snapshot?.room.id;
  useEffect(() => {
    if (!roomId || !localPet) return;
    const previous = previousReply.current;
    const seq = latestReply?.seq ?? 0;
    if (previous?.room === roomId && seq <= previous.seq) return;
    previousReply.current = { room: roomId, seq };
    if (previous?.room === roomId) onReply?.();
  }, [roomId, latestReply?.seq, localPet, onReply]);
  const livePet = localPet ? {
    expression: heartbeat?.pet_expression,
    heartbeatPulsing: heartbeat?.pulsing,
    pulseUntil: heartbeat?.pulse_until,
    conversationId: roomId,
  } : {};

  const [petMood] = useMood(replierReplying ? "running" : "idle", livePet, petSheet);

  const mentionCandidates = mention && !direct
    ? filterMentionCandidates(participants, mention.query)
    : [];
  const safeMentionIndex =
    mentionCandidates.length > 0 ? mentionIndex % mentionCandidates.length : 0;

  const taggedIds = direct ? [] : resolveTaggedParticipantIds(draft, selectedTags, participants);
  // With nobody tagged, the main agent replies unless the person turned that off.
  const effectiveTags = direct
    ? [directParticipantId]
    : replyTargets(taggedIds, replier?.id ?? null, noReply);
  const typedTags = !direct && resolveTaggedParticipantIds(draft, [], participants).length > 0;
  const capBanner = snapshot ? turnCapNotice(snapshot.room) : null;
  const groupReadiness =
    !direct && replier && effectiveTags.includes(replier.id)
      ? readinessStatus(replier.display_name, status)
      : null;

  const scrollToLatest = useCallback(() => {
    const node = listRef.current;
    if (!node) return;
    node.scrollTop = node.scrollHeight;
  }, []);

  const mergeLatestSnapshot = useCallback((next: GroupChatSnapshot) => {
    setSnapshot(next);
    onSnapshot?.(next);
    setMessages((prev) => {
      if (!prev.length) {
        setHasOlder(next.has_more);
        return next.messages;
      }
      const byId = new Map(prev.map((item) => [item.id, item]));
      for (const msg of next.messages) byId.set(msg.id, msg);
      const merged = [...byId.values()].sort((a, b) => a.seq - b.seq);
      return merged;
    });
    setPendingOutbox((current) => {
      if (!current) return null;
      if (next.messages.some((m) => m.client_request_id === current.client_request_id)) {
        try {
          sessionStorage.removeItem(outboxKey);
        } catch {
          // Ignore storage error.
        }
        return null;
      }
      return current;
    });
  }, [onSnapshot]);

  const refresh = useCallback(
    async (silent = false) => {
      if (!silent) setLoading(true);
      try {
        const next = await api<GroupChatSnapshot>(`${basePath}?limit=100`);
        if (!activeRef.current) return;
        mergeLatestSnapshot(next);
        setError("");
      } catch (e) {
        if (activeRef.current) {
          setError(retryable(e, () => void refresh(false)));
        }
      } finally {
        if (activeRef.current && !silent) setLoading(false);
      }
    },
    [mergeLatestSnapshot, basePath],
  );

  useEffect(() => {
    activeRef.current = true;
    void refresh(false);
    const tick = () => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void refresh(true);
    };
    const timer = setInterval(tick, POLL_MS);
    const onVis = () => {
      if (document.visibilityState === "visible") void refresh(true);
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      activeRef.current = false;
      clearInterval(timer);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [refresh]);

  useEffect(() => {
    try {
      if (draft) sessionStorage.setItem(draftKey, draft);
      else sessionStorage.removeItem(draftKey);
    } catch {
      // Ignore storage error.
    }
  }, [draft]);

  useLayoutEffect(() => {
    if (followLatest.current) scrollToLatest();
  }, [messages.length, scrollToLatest]);

  async function loadOlderMessages() {
    if (loadingOlder || !messages.length) return;
    setLoadingOlder(true);
    try {
      const oldestSeq = messages[0].seq;
      const older = await api<GroupChatSnapshot>(
        `${basePath}?before_seq=${oldestSeq}&limit=50`,
      );
      if (!activeRef.current) return;
      setHasOlder(older.has_more);
      setMessages((prev) => {
        const byId = new Map(prev.map((m) => [m.id, m]));
        for (const m of older.messages) byId.set(m.id, m);
        return [...byId.values()].sort((a, b) => a.seq - b.seq);
      });
    } catch (e) {
      if (activeRef.current) setError(retryable(e, () => void loadOlderMessages()));
    } finally {
      if (activeRef.current) setLoadingOlder(false);
    }
  }

  function updateDraft(nextValue: string, cursorPos?: number) {
    setDraft(nextValue);
    const pos = cursorPos ?? nextValue.length;
    const nextMention = findActiveMention(nextValue, pos);
    setMention(nextMention);
    setMentionIndex(0);
  }

  function selectMention(participant: GroupChatParticipant) {
    if (!mention) return;
    const applied = applyMention(draft, mention, participant.handle);
    setDraft(applied.text);
    setMention(null);
    setMentionIndex(0);
    setSelectedTags((prev) =>
      prev.includes(participant.id) ? prev : [...prev, participant.id],
    );
    requestAnimationFrame(() => {
      const node = composerRef.current;
      if (node) {
        node.focus();
        node.setSelectionRange(applied.cursor, applied.cursor);
      }
    });
  }

  function toggleParticipantChip(participant: GroupChatParticipant) {
    if (!taggedIds.includes(participant.id) && effectiveTags.includes(participant.id)) {
      setNoReply(true);
      return;
    }
    setSelectedTags((prev) =>
      prev.includes(participant.id)
        ? prev.filter((id) => id !== participant.id)
        : [...prev, participant.id],
    );
  }

  function storePending(payload: PendingGroupChatMessage | null) {
    setPendingOutbox(payload);
    try {
      if (payload) sessionStorage.setItem(outboxKey, JSON.stringify(payload));
      else sessionStorage.removeItem(outboxKey);
    } catch {
      // Ignore storage error.
    }
  }

  function restorePending(payload: PendingGroupChatMessage) {
    setPendingOutbox((current) => {
      if (current) return current;
      try {
        sessionStorage.setItem(outboxKey, JSON.stringify(payload));
      } catch {
        // Ignore storage error.
      }
      return payload;
    });
  }

  function editPending(payload: PendingGroupChatMessage) {
    setDraft(payload.content);
    setSelectedTags(payload.handoff_to_participant_ids);
    setNoReply(payload.handoff_to_participant_ids.length === 0);
    setReplyTo(
      payload.reply_to_message_id ? messagesById.get(payload.reply_to_message_id) ?? null : null,
    );
    storePending(null);
    requestAnimationFrame(() => composerRef.current?.focus());
  }

  async function submitMessage(payload: PendingGroupChatMessage) {
    if (sending) return;
    discardedMessage.clear();
    setSending(true);
    setError("");
    setPendingOutbox(payload);
    try {
      sessionStorage.setItem(outboxKey, JSON.stringify(payload));
    } catch {
      // Ignore storage error.
    }
    try {
      const result = await api<GroupChatUserMessageResponse>(
        `${basePath}/messages`,
        {
          content: payload.content,
          handoff_to_participant_ids: payload.handoff_to_participant_ids,
          client_request_id: payload.client_request_id,
          reply_to_message_id: payload.reply_to_message_id ?? null,
        },
        "POST",
      );
      if (!activeRef.current) return;
      try {
        sessionStorage.removeItem(outboxKey);
      } catch {
        // Ignore storage error.
      }
      setPendingOutbox(null);
      setDraft("");
      setSelectedTags([]);
      setNoReply(false);
      setReplyTo(null);
      setMention(null);
      setMessages((prev) => {
        const byId = new Map(prev.map((m) => [m.id, m]));
        byId.set(result.message.id, result.message);
        return [...byId.values()].sort((a, b) => a.seq - b.seq);
      });
      setSnapshot((prev) =>
        prev
          ? {
              ...prev,
              room: result.room,
              latest_seq: Math.max(prev.latest_seq, result.message.seq),
              turn_cap_reached: result.turn_cap_reached,
            }
          : prev,
      );
      followLatest.current = true;
      setAway(false);
    } catch (e) {
      if (activeRef.current) {
        setError(retryable(e, () => void submitMessage(payload)));
      }
    } finally {
      if (activeRef.current) setSending(false);
    }
  }

  function handleSend() {
    const trimmed = draft.trim();
    if (!trimmed || sending || !storageReady) return;
    void submitMessage({
      client_request_id: randomUuid(),
      content: trimmed,
      handoff_to_participant_ids: effectiveTags,
      reply_to_message_id: replyTo?.id ?? null,
    });
  }

  async function handleAddExternalAgent(event: React.FormEvent) {
    event.preventDefault();
    if (!newName.trim() || managing) return;
    setManaging(true);
    setError("");
    setNotice("");
    try {
      const created = await api<GroupChatCreateParticipantResponse>(
        "/group-chat/participants",
        {
          display_name: newName.trim(),
          description: newDescription.trim(),
        },
        "POST",
      );
      if (!activeRef.current) return;
      setNewName("");
      setNewDescription("");
      setAdding(false);
      setCodeCopied(false);
      setCredential({
        participantName: created.participant.display_name,
        handle: created.participant.handle,
        mcpUrl: created.mcp_url,
        bearerToken: created.bearer_token,
        rotated: false,
      });
      await refresh(true);
    } catch (e) {
      if (activeRef.current) setError(e);
    } finally {
      if (activeRef.current) setManaging(false);
    }
  }

  function closeAdding() {
    if (managing) return;
    setAdding(false);
    setError("");
  }

  function closeCode() {
    setConfirmCloseCode(false);
    setCredential(null);
    setCodeCopied(false);
  }

  async function handleUpdateParticipant(
    participant: GroupChatParticipant,
    patch: {
      display_name?: string;
      description?: string;
      enabled?: boolean;
      rotate_token?: boolean;
      revoke?: boolean;
    },
    successMessage: string,
  ) {
    if (managing) return;
    setManaging(true);
    setError("");
    setNotice("");
    try {
      const updated = await api<GroupChatUpdateParticipantResponse>(
        `/group-chat/participants/${encodeURIComponent(participant.id)}`,
        {
          ...patch,
          expected_version: participant.version,
        },
        "PUT",
      );
      if (!activeRef.current) return;
      if (updated.bearer_token) {
        setCodeCopied(false);
        setCredential({
          participantName: updated.participant.display_name,
          handle: updated.participant.handle,
          mcpUrl: updated.mcp_url || snapshot?.mcp_url || "",
          bearerToken: updated.bearer_token,
          rotated: true,
        });
      }
      setEditingId(null);
      setNotice(successMessage);
      await refresh(true);
    } catch (e) {
      if (activeRef.current) setError(retryable(e, () => void handleUpdateParticipant(participant, patch, successMessage)));
    } finally {
      if (activeRef.current) setManaging(false);
    }
  }

  async function selectParticipantPet(participant: GroupChatParticipant, petId: string | null) {
    const current = participantsById.get(participant.id) ?? participant;
    const change: { pet?: PetRef; clear_pet?: boolean } = petId
      ? { pet: { agent_key: agentKey, pet_id: petId } }
      : { clear_pet: true };
    try {
      const updated = await api<GroupChatUpdateParticipantResponse>(
        `/group-chat/participants/${encodeURIComponent(participant.id)}`,
        { ...change, expected_version: current.version },
        "PUT",
      );
      if (activeRef.current) setPetFor(updated.participant);
    } finally {
      // A lost response may still have saved; the next snapshot shows what stuck.
      await refresh(true);
    }
  }

  async function copyText(
    text: string,
    field: "url" | "token" | "chatgptUrl" | "wakeupPrompt",
  ) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedField(field);
      if (field === "token") setCodeCopied(true);
      setTimeout(() => {
        if (activeRef.current) setCopiedField((prev) => (prev === field ? null : prev));
      }, 2000);
    } catch {
      setError("Can't copy this text. Select it and copy it.");
    }
  }

  const pluginReadiness = pluginReadinessSummary(snapshot?.plugin_readiness);

  const checkPluginReadiness = useCallback(async () => {
    if (direct) return;
    setCheckingReadiness(true);
    try {
      const nextReadiness = await api<ChatGptPluginReadiness>("/group-chat/chatgpt-plugin/readiness");
      if (!activeRef.current) return;
      setSnapshot((prev) =>
        prev
          ? {
              ...prev,
              public_url: nextReadiness.public_url ?? prev.public_url,
              plugin_readiness: nextReadiness,
            }
          : prev,
      );
    } catch {
      // Fall back to the latest snapshot state on transient polling errors.
    } finally {
      if (activeRef.current) setCheckingReadiness(false);
    }
  }, [direct]);

  useEffect(() => {
    if (drawerOpen && !direct) {
      void checkPluginReadiness();
    }
  }, [drawerOpen, direct, checkPluginReadiness]);

  function senderOf(msg: GroupChatMessage) {
    const isUser = msg.sender_kind === "user";
    const isKadan = msg.sender_kind === "kadan_agent";
    const participant = msg.participant_id ? participantsById.get(msg.participant_id) : null;
    const avatar = participant ?? {
      kind: isKadan ? ("kadan_agent" as const) : ("external_agent" as const),
      agent_key: isKadan ? agentKey : null,
      handle: msg.sender_name,
      pet: null,
    };
    const name = isUser ? profile.display_name : participant?.display_name ?? msg.sender_name;
    const seed = isUser ? USER_SEED : isKadan ? agentKey : avatar.handle;
    return { isUser, isKadan, participant, avatar, name, seed };
  }

  function senderAvatar(msg: GroupChatMessage, size: number) {
    const sender = senderOf(msg);
    return sender.isUser
      ? <UserAvatar profile={profile} size={size} />
      : <ParticipantAvatar participant={sender.avatar} size={size} />;
  }

  function jumpToMessage(id: string) {
    const node = listRef.current?.querySelector<HTMLElement>(`[data-message-id="${id}"]`);
    if (!node) return;
    node.scrollIntoView({ block: "center", behavior: "smooth" });
    node.classList.add("flash");
    setTimeout(() => node.classList.remove("flash"), 1200);
  }

  function startReply(msg: GroupChatMessage) {
    setReplyTo(msg);
    const sender = senderOf(msg);
    if (!sender.isUser && sender.participant && isParticipantActive(sender.participant)) {
      setSelectedTags((prev) => (prev.includes(sender.participant!.id) ? prev : [...prev, sender.participant!.id]));
    }
    requestAnimationFrame(() => composerRef.current?.focus());
  }

  return (
    <section className="group-chat" aria-label={direct ? `Chat with ${directAgent?.display_name ?? "agent"}` : "Group Chat"}>
      {direct ? (
        <header className="screen-head group-chat-head">
          {directAgent && <ParticipantAvatar participant={directAgent} size={32} />}
          <div className="group-chat-title">
            <h1 className="screen-title">{directAgent?.display_name ?? "Private chat"}</h1>
            {directAgent && (
              <span className="quiet">
                {participantStatusBadge(directAgent).label} · {formatLastSeen(directAgent.last_seen_at)}
              </span>
            )}
          </div>
          {directAgent && directAgent.revoked_at === null && (
            <button type="button" onClick={() => setPetFor(directAgent)}>
              <PawPrint size={16} />
              Edit pet
            </button>
          )}
        </header>
      ) : (
      <header className="screen-head group-chat-head group-chat-mobile-head">
        <span className="member-stack gc-head-members" aria-hidden="true">
          <UserAvatar profile={profile} size={28} />
          {activeParticipants.slice(0, 4).map((participant) => (
            <ParticipantAvatar key={participant.id} participant={participant} size={28} />
          ))}
        </span>
        <div className="group-chat-title">
          <h1 className="screen-title">{snapshot?.room.title || "Group Chat"}</h1>
        </div>
        <button
          type="button"
          className={drawerOpen ? "selected" : ""}
          aria-expanded={drawerOpen}
          onClick={() => setDrawerOpen((open) => !open)}
        >
          <Users size={16} />
          People & agents
          <span className="gc-head-count">
            {activeParticipants.length} {activeParticipants.length === 1 ? "agent" : "agents"}
          </span>
        </button>
      </header>
      )}

      {notice && (
        <Notice tone="success" className="group-chat-notice" onDismiss={() => setNotice("")}>{notice}</Notice>
      )}

      {capBanner && (
        <Notice tone="warning" className="group-chat-notice">{capBanner}</Notice>
      )}

      <div className={`group-chat-body ${drawerOpen ? "with-drawer" : ""}`}>
        <div className="group-chat-main">
          {!direct && (
            <div className="chat-top-actions gc-top-actions desktop-only">
              <span className="member-stack gc-head-members" aria-hidden="true">
                <UserAvatar profile={profile} size={24} />
                {activeParticipants.slice(0, 4).map((participant) => (
                  <ParticipantAvatar key={participant.id} participant={participant} size={24} />
                ))}
              </span>
              <button
                type="button"
                className={`gc-top-people ${drawerOpen ? "selected" : ""}`}
                aria-expanded={drawerOpen}
                onClick={() => setDrawerOpen((open) => !open)}
              >
                People & agents
                <span className="gc-head-count">
                  {activeParticipants.length} {activeParticipants.length === 1 ? "agent" : "agents"}
                </span>
              </button>
            </div>
          )}
          <div
            className="group-chat-stream"
            ref={listRef}
            tabIndex={-1}
            onScroll={() => {
              const node = listRef.current;
              if (!node) return;
              const nearBottom =
                node.scrollHeight - node.scrollTop - node.clientHeight <= NEAR_LATEST;
              followLatest.current = nearBottom;
              setAway(!nearBottom);
            }}
          >
            {hasOlder && (
              <div className="group-chat-load-older">
                <button
                  type="button"
                  disabled={loadingOlder}
                  onClick={() => void loadOlderMessages()}
                >
                  {loadingOlder ? "Loading earlier messages…" : "Load earlier messages"}
                </button>
              </div>
            )}

            {loading && !messages.length ? (
              <div className="group-chat-empty" role="status">
                {direct ? "Loading chat…" : "Loading Group Chat…"}
              </div>
            ) : !messages.length && direct ? (
              <div className="group-chat-empty">
                {directAgent && <ParticipantAvatar participant={directAgent} size={72} state="waving" />}
                <h2>Your private chat with {directAgent?.display_name ?? "this agent"}</h2>
                <p className="quiet">
                  Only you and {directAgent?.display_name ?? "this agent"} can see this chat. Every
                  message you send here asks {directAgent?.display_name ?? "it"} to reply.
                </p>
              </div>
            ) : !messages.length ? (
              <div className="group-chat-empty">
                <span className="gc-empty-emblem" aria-hidden="true">
                  <Users size={26} />
                </span>
                <h2>Say hello to the group</h2>
                <p className="quiet">
                  {!replier
                    ? "Type @ to ask an agent to reply."
                    : activeParticipants.length > 1
                      ? "Type @ to ask a different agent to reply."
                      : `Messages here go to ${replier.display_name}. Invite another agent to chat as a group.`}
                </p>
                {activeParticipants.length <= 1 && (
                  <button type="button" className="primary" onClick={() => setDrawerOpen(true)}>
                    Invite an agent
                  </button>
                )}
              </div>
            ) : (
              groupChatRows(messages).map(({ message: msg, startsBlock, dayLabel }) => {
                const { isUser, isKadan, avatar, name, seed } = senderOf(msg);
                const repliedTo = msg.reply_to_message_id ? messagesById.get(msg.reply_to_message_id) : null;
                return (
                  <div key={msg.id} className="gc-row">
                    {dayLabel && (
                      <div className="gc-day" role="separator">
                        <span>{dayLabel}</span>
                      </div>
                    )}
                    <article
                      className={`gc-message ${startsBlock ? "starts-block" : "continues"} ${isUser ? "is-user" : isKadan ? "is-kadan" : "is-external"}`}
                      style={{ "--avatar-h": agentHue(seed) } as CSSProperties}
                      aria-label={`${name} at ${formatMessageTime(msg.created_at)}`}
                      data-message-id={msg.id}
                    >
                      {msg.reply_to_message_id && (
                        <button
                          type="button"
                          className="gc-reply-ref"
                          disabled={!repliedTo}
                          onClick={() => repliedTo && jumpToMessage(repliedTo.id)}
                        >
                          {repliedTo ? (
                            <>
                              {senderAvatar(repliedTo, 16)}
                              <strong>{senderOf(repliedTo).name}</strong>
                              <span>{messageSnippet(repliedTo.content)}</span>
                            </>
                          ) : (
                            <span>Replying to an earlier message</span>
                          )}
                        </button>
                      )}
                      <div className="gc-actions">
                        <button type="button" className="icon" aria-label={`Reply to ${name}`} title="Reply"
                          onClick={() => startReply(msg)}>
                          <CornerUpLeft size={15} />
                        </button>
                      </div>
                      <div className="gc-gutter">
                        {startsBlock ? (
                          isUser ? (
                            <button type="button" className="gc-avatar-button" aria-label="Edit your profile" title="Edit your profile"
                              onClick={onEditProfile}>
                              <UserAvatar profile={profile} size={40} />
                            </button>
                          ) : (
                            <ParticipantAvatar participant={avatar} size={40} state={isKadan && msg.id === latestReply?.id && !replierReplying ? petMood : "idle"} />
                          )
                        ) : (
                          <time className="gc-hover-time" dateTime={msg.created_at} title={formatFullTime(msg.created_at)}>
                            {formatMessageTime(msg.created_at)}
                          </time>
                        )}
                      </div>
                      <div className="gc-body">
                        {startsBlock && (
                          <header className="gc-message-head">
                            <strong className="gc-name">{name}</strong>
                            {!isUser && (
                              <StatusPill tone={isKadan ? "ok" : "muted"}>
                                {isKadan ? "Kadan" : "Outside agent"}
                              </StatusPill>
                            )}
                            <time className="gc-time" dateTime={msg.created_at} title={formatFullTime(msg.created_at)}>
                              {formatMessageTime(msg.created_at)}
                            </time>
                          </header>
                        )}
                        <div className="gc-message-content">
                          <Markdown mentions={mentionHandles}>{msg.content}</Markdown>
                        </div>
                        {msg.handoff_suppressed && (
                          <footer className="gc-message-foot">
                            {msg.handoff_suppressed && (
                              <span className="gc-handoff-chip suppressed">
                                {TURN_PAUSED}
                              </span>
                            )}
                          </footer>
                        )}
                      </div>
                    </article>
                  </div>
                );
              })
            )}
          </div>

          {away && (
            <button
              type="button"
              className="gc-jump-latest"
              onClick={() => {
                followLatest.current = true;
                setAway(false);
                scrollToLatest();
              }}
            >
              <ArrowDown size={14} />
              Latest
            </button>
          )}

          <div className="gc-composer-wrap">
            <ChatComposer
              id="group-chat-input"
              className="gc-composer"
              inputRef={composerRef}
              label={direct ? `Message ${directAgent?.display_name ?? "this agent"}` : "Message Group Chat"}
              placeholder={
                direct
                  ? `Message ${directAgent?.display_name ?? "this agent"}`
                  : "Message the group"
              }
              value={draft}
              onChange={updateDraft}
              onSubmit={handleSend}
              canSend={!!draft.trim() && !sending && storageReady}
              disabled={!storageReady || sending}
              sending={sending}
              voice={storageReady}
              onKeyDown={(event) => {
                if (mention && mentionCandidates.length > 0) {
                  if (event.key === "ArrowDown") {
                    event.preventDefault();
                    setMentionIndex((idx) => (idx + 1) % mentionCandidates.length);
                    return;
                  }
                  if (event.key === "ArrowUp") {
                    event.preventDefault();
                    setMentionIndex(
                      (idx) => (idx - 1 + mentionCandidates.length) % mentionCandidates.length,
                    );
                    return;
                  }
                  if (event.key === "Enter" || event.key === "Tab") {
                    event.preventDefault();
                    selectMention(mentionCandidates[safeMentionIndex]);
                    return;
                  }
                  if (event.key === "Escape") {
                    event.preventDefault();
                    setMention(null);
                    return;
                  }
                }
                if (event.key === "Escape" && replyTo) {
                  event.preventDefault();
                  setReplyTo(null);
                }
              }}
              problem={!adding && !editingId && !credential && (
                <ProblemMessage error={error} about={{ item: "chat" }} onDismiss={() => setError("")} />
              )}
              unsent={pendingOutbox && !sending ? {
                content: pendingOutbox.content,
                onRetry: () => void submitMessage(pendingOutbox),
                onEdit: () => editPending(pendingOutbox),
                onDiscard: () => {
                  storePending(null);
                  discardedMessage.discard(pendingOutbox);
                },
              } : null}
              discarded={discardedMessage.notice}
              notices={<>
                {!direct && activeParticipants.length > 0 && (
                  <div className="gc-tag-bar" aria-label="Ask an agent to reply">
                    <span className="quiet gc-tag-label">
                      <AtSign size={13} aria-hidden="true" />
                      Ask to reply:
                    </span>
                    {activeParticipants.map((participant) => {
                      const selected = effectiveTags.includes(participant.id);
                      return (
                        <button
                          key={participant.id}
                          type="button"
                          className={`gc-chip ${selected ? "selected" : ""}`}
                          aria-pressed={selected}
                          onClick={() => toggleParticipantChip(participant)}
                        >
                          <ParticipantAvatar participant={participant} size={18} />
                          <span>{participant.display_name}</span>
                        </button>
                      );
                    })}
                  </div>
                )}
                {mention && mentionCandidates.length > 0 && (
                  <ul className="gc-mention-menu" role="listbox" aria-label="Tag an agent">
                    {mentionCandidates.map((candidate, index) => (
                      <li key={candidate.id} role="option" aria-selected={index === safeMentionIndex}>
                        <button
                          type="button"
                          className={index === safeMentionIndex ? "active" : ""}
                          onPointerDown={(event) => {
                            if (event.pointerType === "mouse") {
                              event.preventDefault();
                              selectMention(candidate);
                            }
                          }}
                          onClick={() => selectMention(candidate)}
                        >
                          <ParticipantAvatar participant={candidate} size={22} />
                          <strong>{candidate.display_name}</strong>
                          <span className="quiet">@{candidate.handle}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </>}
              status={replier && replierReplying ? (
                <div className="gc-replying" role="status">
                  <ParticipantAvatar participant={replier} size={20} state={localPet ? petMood : "running"} />
                  <span>
                    <strong>{replier.display_name}</strong> is replying
                  </span>
                  <span className="gc-replying-dots" aria-hidden="true"><i /><i /><i /></span>
                </div>
              ) : groupReadiness ? (
                <ChatStatusLine status={groupReadiness} onFix={onOpenSettings} />
              ) : undefined}
              context={replyTo && (
                <div className="gc-replying-to">
                  <CornerUpLeft size={14} aria-hidden="true" />
                  <span className="gc-replying-to-text">
                    Replying to <strong>{senderOf(replyTo).name}</strong>
                    <span className="quiet"> {messageSnippet(replyTo.content, 60)}</span>
                  </span>
                  <button type="button" className="icon" aria-label="Cancel reply" title="Cancel reply" onClick={() => setReplyTo(null)}>
                    <X size={14} />
                  </button>
                </div>
              )}
              // The "Ask to reply" chips already show who will answer; the hint stays only when no one will.
              hint={!direct && activeParticipants.length > 0 && effectiveTags.length > 0 ? undefined : (
                <span className="quiet gc-composer-hint">
                  {effectiveTags.length > 0 ? (
                    <>
                      <span className="member-stack" aria-hidden="true">
                        {effectiveTags.map((id) => {
                          const target = participantsById.get(id);
                          return target ? <ParticipantAvatar key={id} participant={target} size={18} /> : null;
                        })}
                      </span>
                      {replyHint(effectiveTags.map((id) => participantsById.get(id)?.display_name || "agent"))}
                    </>
                  ) : (
                    replyHint([])
                  )}
                </span>
              )}
              more={direct ? undefined : effectiveTags.length > 0 ? [
                {
                  label: "Don't ask anyone to reply",
                  onSelect: () => {
                    setSelectedTags([]);
                    setNoReply(true);
                  },
                  disabled: typedTags,
                  title: typedTags ? "Remove the @ tags from your message first." : undefined,
                },
              ] : replier ? [
                { label: `Ask ${replier.display_name} to reply`, onSelect: () => setNoReply(false) },
              ] : undefined}
            />
          </div>
        </div>

        {drawerOpen && (
          <>
            <button
              type="button"
              className="gc-drawer-scrim"
              tabIndex={-1}
              aria-label="Close panel"
              title="Close panel"
              onClick={() => setDrawerOpen(false)}
            />
            <aside className="group-chat-drawer" aria-label="People and agents">
            <header className="gc-drawer-head">
              <h2>People & agents</h2>
              <button
                type="button"
                className="icon"
                aria-label="Close panel" title="Close panel"
                onClick={() => setDrawerOpen(false)}
              >
                <X size={16} />
              </button>
            </header>

            <div className="gc-participants-list">
              <div className="gc-participant-card">
                <div className="gc-participant-top">
                  <UserAvatar profile={profile} size={36} />
                  <div className="gc-participant-name">
                    <strong>{profile.display_name}</strong>
                  </div>
                  <StatusPill>You</StatusPill>
                  <CardMenu
                    label={`Options for ${profile.display_name}`}
                    items={[{ label: "Edit profile", icon: <UserRound size={14} />, onSelect: onEditProfile }]}
                  />
                </div>
              </div>
              {participants.map((participant) => {
                const badge = participantStatusBadge(participant);
                const isExternal = participant.kind === "external_agent";
                const isRevoked = participant.revoked_at !== null;
                const items: CardMenuItem[] = !isExternal
                  ? [{ label: "Edit pet", icon: <PawPrint size={14} />, onSelect: onEditAgentPet }]
                  : isRevoked
                    ? []
                    : [
                        { label: "Edit pet", icon: <PawPrint size={14} />, onSelect: () => setPetFor(participant) },
                        {
                          label: "Rename",
                          icon: <Pencil size={14} />,
                          onSelect: () => {
                            setError("");
                            setEditingId(participant.id);
                            setEditName(participant.display_name);
                            setEditDescription(participant.description);
                          },
                        },
                        {
                          label: participant.enabled ? "Pause" : "Resume",
                          icon: participant.enabled ? <Pause size={14} /> : <Play size={14} />,
                          onSelect: () =>
                            void handleUpdateParticipant(
                              participant,
                              { enabled: !participant.enabled },
                              participant.enabled
                                ? `Paused ${participant.display_name}.`
                                : `Resumed ${participant.display_name}.`,
                            ),
                        },
                        {
                          label: "Replace connection code",
                          icon: <KeyRound size={14} />,
                          onSelect: () => setConfirmNewCode(participant),
                        },
                        {
                          label: "Disconnect",
                          icon: <ShieldOff size={14} />,
                          danger: true,
                          onSelect: () => setConfirmDisconnect(participant),
                        },
                      ];
                return (
                  <div
                    key={participant.id}
                    className={`gc-participant-card ${isRevoked ? "is-revoked" : ""}`}
                  >
                    <div className="gc-participant-top">
                      <ParticipantAvatar participant={participant} size={36} />
                      <div className="gc-participant-name">
                        <strong>{participant.display_name}</strong>
                      </div>
                      <StatusPill
                        tone={badge.tone}
                        title={isExternal ? formatLastSeen(participant.last_seen_at) : undefined}
                      >
                        {badge.label}
                      </StatusPill>
                      {items.length > 0 && (
                        <CardMenu
                          label={`Options for ${participant.display_name}`}
                          items={items}
                          disabled={managing}
                        />
                      )}
                    </div>
                    <ProblemDetails detail={participantProblem(participant)} />
                  </div>
                );
              })}
              <button
                type="button"
                className="primary gc-add-agent"
                onClick={() => {
                  setError("");
                  setAdding(true);
                }}
              >
                <Plus size={15} />
                Connect an AI agent
              </button>
            </div>

            {snapshot && (
              <section className="gc-connection-box" aria-labelledby="gc-chatgpt-title">
                <div className="gc-connection-head">
                  <div className="gc-connection-title">
                    <h3 id="gc-chatgpt-title">Connect ChatGPT</h3>
                    <StatusPill tone={pluginReadiness.badgeTone}>
                      {pluginReadiness.badgeLabel}
                    </StatusPill>
                  </div>
                  <button
                    type="button"
                    className="icon"
                    aria-label="Check ChatGPT setup again"
                    title="Check ChatGPT setup again"
                    disabled={checkingReadiness}
                    onClick={() => void checkPluginReadiness()}
                  >
                    <RefreshCw size={14} className={checkingReadiness ? "spin" : ""} />
                  </button>
                </div>
                <p className="quiet gc-connection-line">{pluginReadiness.detail}</p>
                {pluginReadiness.ready ? (
                  <button
                    type="button"
                    className="primary gc-connection-action"
                    onClick={() => setChatgptStep(0)}
                  >
                    Start setup
                  </button>
                ) : (
                  !pluginReadiness.checking && (
                    <>
                      {onOpenRemoteAccess && (
                        <button
                          type="button"
                          className="primary gc-connection-action"
                          onClick={onOpenRemoteAccess}
                        >
                          <Settings size={14} aria-hidden="true" />
                          {pluginReadiness.actionLabel}
                        </button>
                      )}
                      <details className="problem-details gc-readiness-details">
                        <summary>Details</summary>
                        {pluginReadiness.serviceMessage && <p>{pluginReadiness.serviceMessage}</p>}
                        <ul className="gc-readiness-list" aria-label="What ChatGPT needs">
                          {pluginReadiness.checklist.map((item) => (
                            <li
                              key={item.id}
                              className={`gc-readiness-item ${item.done ? "is-done" : "is-pending"}`}
                            >
                              {item.done ? (
                                <CheckCircle2 size={14} aria-label="Done" />
                              ) : (
                                <Circle size={14} aria-label="Not yet" />
                              )}
                              <span>{item.label}</span>
                            </li>
                          ))}
                        </ul>
                      </details>
                    </>
                  )
                )}
              </section>
            )}

          </aside>
          </>
        )}
      </div>
      {chatgptStep !== null && snapshot && (
        <FormDialog
          title={CHATGPT_STEP_TITLES[chatgptStep]}
          labelledBy="gc-chatgpt-setup-title"
          className="gc-chatgpt-dialog"
          onClose={() => setChatgptStep(null)}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setChatgptStep(chatgptStep + 1 < CHATGPT_SETUP_STEPS ? chatgptStep + 1 : null);
            }}
          >
            <p className="field-hint gc-step-count">
              Step {chatgptStep + 1} of {CHATGPT_SETUP_STEPS}
            </p>
            {chatgptStep === 0 && (
              <>
                <p>
                  In ChatGPT, open <strong>Plugins</strong>, select <strong>+</strong>, then select{" "}
                  <strong>Add custom MCP server</strong>.
                </p>
                <p className="field-hint">
                  Keep <strong>Server URL</strong> selected.
                </p>
              </>
            )}
            {chatgptStep === 1 && (
              <>
                <span className="field-hint">Address to paste</span>
                <div className="gc-copy-row">
                  <code>{snapshot.plugin_readiness?.mcp_url || snapshot.mcp_url}</code>
                  <button
                    type="button"
                    aria-label="Copy address"
                    onClick={() =>
                      void copyText(snapshot.plugin_readiness?.mcp_url || snapshot.mcp_url, "chatgptUrl")
                    }
                  >
                    {copiedField === "chatgptUrl" ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                    {copiedField === "chatgptUrl" ? "Copied" : "Copy"}
                  </button>
                </div>
                <p>
                  Paste it in ChatGPT, choose <strong>OAuth</strong>, then select <strong>Create as a plugin</strong>.
                </p>
              </>
            )}
            {chatgptStep === 2 && (
              <>
                <p>When ChatGPT asks, sign in with your Kadan password.</p>
                <p>Choose or create an AI agent in ChatGPT, then turn on the Kadan plugin for that agent.</p>
              </>
            )}
            {chatgptStep === 3 && (
              <>
                <p>Send this message to the agent you chose in ChatGPT.</p>
                <div className="gc-prompt-box">
                  <p className="gc-prompt-text">{CHATGPT_WAKEUP_MESSAGE}</p>
                  <button
                    type="button"
                    className="gc-prompt-copy"
                    onClick={() => void copyText(CHATGPT_DOT_WAKEUP_PROMPT, "wakeupPrompt")}
                  >
                    {copiedField === "wakeupPrompt" ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                    {copiedField === "wakeupPrompt" ? "Copied" : "Copy message"}
                  </button>
                </div>
              </>
            )}
            <ProblemMessage error={error} onDismiss={() => setError("")} />
            <div className="form-actions">
              <button
                type="button"
                onClick={() => setChatgptStep(chatgptStep === 0 ? null : chatgptStep - 1)}
              >
                {chatgptStep === 0 ? "Cancel" : "Back"}
              </button>
              <button type="submit" className="primary">
                {chatgptStep + 1 < CHATGPT_SETUP_STEPS ? "Next" : "Done"}
              </button>
            </div>
          </form>
        </FormDialog>
      )}
      {adding && (
        <FormDialog title="Connect an AI agent" labelledBy="gc-add-agent-title" onClose={closeAdding}>
          <form onSubmit={(e) => void handleAddExternalAgent(e)}>
            <label>
              Name
              <input
                type="text"
                autoFocus
                maxLength={200}
                value={newName}
                disabled={managing}
                onChange={(e) => setNewName(e.target.value)}
                required
              />
            </label>
            <label>
              What it helps with (optional)
              <input
                type="text"
                maxLength={500}
                value={newDescription}
                disabled={managing}
                onChange={(e) => setNewDescription(e.target.value)}
              />
            </label>
            <ProblemMessage error={error} onDismiss={() => setError("")} />
            <div className="form-actions">
              <button type="button" disabled={managing} onClick={closeAdding}>Cancel</button>
              <button type="submit" className="primary" disabled={!newName.trim() || managing}>
                {managing ? busyLabel("Connect") : "Connect"}
              </button>
            </div>
          </form>
        </FormDialog>
      )}
      {editingParticipant && (
        <FormDialog
          title={`Rename "${editingParticipant.display_name}"`}
          labelledBy="gc-rename-title"
          onClose={() => !managing && setEditingId(null)}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (!editName.trim()) return;
              void handleUpdateParticipant(
                editingParticipant,
                { display_name: editName.trim(), description: editDescription.trim() },
                `Saved changes for ${editName.trim()}.`,
              );
            }}
          >
            <label>
              Name
              <input
                type="text"
                autoFocus
                maxLength={200}
                value={editName}
                disabled={managing}
                onChange={(e) => setEditName(e.target.value)}
                required
              />
            </label>
            <label>
              What it helps with (optional)
              <input
                type="text"
                maxLength={500}
                value={editDescription}
                disabled={managing}
                onChange={(e) => setEditDescription(e.target.value)}
              />
            </label>
            <ProblemMessage error={error} onDismiss={() => setError("")} />
            <div className="form-actions">
              <button type="button" disabled={managing} onClick={() => setEditingId(null)}>Cancel</button>
              <button type="submit" className="primary" disabled={!editName.trim() || managing}>
                {managing ? busyLabel("Save") : "Save"}
              </button>
            </div>
          </form>
        </FormDialog>
      )}
      {credential && (
        <FormDialog
          title={credential.rotated
            ? `New connection code for "${credential.participantName}"`
            : `Connect "${credential.participantName}"`}
          labelledBy="gc-code-title"
          className="gc-code-dialog"
          onClose={() => (codeCopied ? closeCode() : setConfirmCloseCode(true))}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (codeCopied) closeCode();
              else setConfirmCloseCode(true);
            }}
          >
            <p className="field-hint">
              Paste this code where {credential.participantName} asks for it in the other app. You'll only see it once.
            </p>
            <span className="field-hint">Connection code</span>
            <div className="gc-copy-row">
              <code>{credential.bearerToken}</code>
              <button
                type="button"
                aria-label="Copy connection code"
                onClick={() => void copyText(credential.bearerToken, "token")}
              >
                {copiedField === "token" ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                {copiedField === "token" ? "Copied" : "Copy"}
              </button>
            </div>
            {(snapshot?.plugin_readiness?.mcp_url || credential.mcpUrl) && (
              <>
                <span className="field-hint">Group Chat address</span>
                <div className="gc-copy-row">
                  <code>{snapshot?.plugin_readiness?.mcp_url || credential.mcpUrl}</code>
                  <button
                    type="button"
                    aria-label="Copy Group Chat address"
                    onClick={() =>
                      void copyText(snapshot?.plugin_readiness?.mcp_url || credential.mcpUrl, "url")
                    }
                  >
                    {copiedField === "url" ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
                    {copiedField === "url" ? "Copied" : "Copy"}
                  </button>
                </div>
              </>
            )}
            <ProblemMessage error={error} onDismiss={() => setError("")} />
            <div className="form-actions">
              <button type="submit" className="primary">Done</button>
            </div>
          </form>
          {confirmCloseCode && (
            <ConfirmDialog
              title={`Close without copying the connection code for "${credential.participantName}"?`}
              message="Once you close this, you'll need a new connection code."
              confirm="Close"
              onConfirm={closeCode}
              onClose={() => setConfirmCloseCode(false)}
            />
          )}
        </FormDialog>
      )}
      {confirmNewCode && (
        <ConfirmDialog
          title={`Replace the connection code for "${confirmNewCode.display_name}"?`}
          message="The current code stops working as soon as you replace it."
          confirm="Replace"
          tone="primary"
          onConfirm={() =>
            handleUpdateParticipant(
              confirmNewCode,
              { rotate_token: true },
              "",
            )
          }
          onClose={() => setConfirmNewCode(null)}
        />
      )}
      {confirmDisconnect && (
        <ConfirmDialog
          title={`Disconnect "${confirmDisconnect.display_name}"?`}
          message={`${confirmDisconnect.display_name} will permanently lose this connection to Group Chat.`}
          confirm="Disconnect"
          onConfirm={() =>
            handleUpdateParticipant(
              confirmDisconnect,
              { revoke: true },
              `Disconnected ${confirmDisconnect.display_name}.`,
            )
          }
          onClose={() => setConfirmDisconnect(null)}
        />
      )}
      {petFor && (
        <PetEditor
          agentKey={agentKey}
          agentName={petFor.display_name}
          selected={petForJob}
          onSelect={(petId) => selectParticipantPet(petFor, petId)}
          onRefreshSelection={() => refresh(true)}
          onClose={() => setPetFor(null)}
        />
      )}
    </section>
  );
}

/** Group Chat's forms in the shared dialog; the title shows top left with × beside it. */
function FormDialog({
  title,
  className = "",
  onClose,
  children,
}: {
  title: React.ReactNode;
  labelledBy?: string;
  className?: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <Dialog title={title} onClose={onClose} className={`form-dialog ${className}`.trim()}>
      {children}
    </Dialog>
  );
}

interface CardMenuItem {
  label: string;
  icon: React.ReactNode;
  onSelect: () => void;
  danger?: boolean;
}

/** The "…" menu on a people & agents card. */
function CardMenu({ label, items, disabled = false }: { label: string; items: CardMenuItem[]; disabled?: boolean }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setOpen(false), []);
  const placement = usePopover(open, close, root, 220);
  return (
    <div className="gc-card-menu" ref={root}>
      <button
        type="button"
        className="icon"
        aria-label={label}
        title="More options"
        aria-haspopup="menu"
        aria-expanded={open}
        disabled={disabled}
        onClick={() => setOpen((value) => !value)}
      >
        <MoreHorizontal size={16} aria-hidden="true" />
      </button>
      {open && (
        <div className={`menu is-${placement}`} role="menu">
          {items.map((item) => (
            <button
              key={item.label}
              type="button"
              role="menuitem"
              className={item.danger ? "danger" : undefined}
              onClick={() => {
                setOpen(false);
                item.onSelect();
              }}
            >
              {item.icon}
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
