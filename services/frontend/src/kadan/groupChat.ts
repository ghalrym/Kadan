import type { PetRef } from "./profile";
import type { StatusTone } from "./ui";

export type GroupChatParticipantKind = "kadan_agent" | "external_agent";
export type GroupChatSenderKind = "user" | "kadan_agent" | "external_agent";
export type GroupChatPushStatus =
  | "built_in"
  | "active"
  | "idle"
  | "paused"
  | "revoked"
  | "expired"
  | "error";

export interface GroupChatRoom {
  id: string;
  title: string;
  kind?: "group" | "direct";
  direct_participant_id?: string | null;
  consecutive_agent_turns: number;
  max_consecutive_agent_turns: number;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface GroupChatParticipant {
  id: string;
  room_id: string;
  handle: string;
  display_name: string;
  kind: GroupChatParticipantKind;
  agent_key: string | null;
  machine_id?: string | null;
  computer_name?: string | null;
  online?: boolean | null;
  description: string;
  enabled: boolean;
  revoked_at: string | null;
  last_seen_at: string | null;
  cursor_seq: number;
  pet: PetRef | null;
  version: number;
  created_at: string;
  updated_at: string;
  push_status: GroupChatPushStatus;
  push_status_detail: string;
  active_subscriptions: number;
}

export interface GroupChatMessage {
  id: string;
  room_id: string;
  seq: number;
  sender_kind: GroupChatSenderKind;
  participant_id: string | null;
  sender_name: string;
  content: string;
  handoff_to_participant_ids: string[];
  handoff_suppressed: boolean;
  reply_to_message_id: string | null;
  client_request_id: string | null;
  created_at: string;
}

export type ChatGptPluginBlockingReason =
  | "owner_password_required"
  | "tailscale_not_installed"
  | "tailscale_service_stopped"
  | "tailscale_needs_login"
  | "tailscale_needs_approval"
  | "tailscale_stopped"
  | "tailscale_starting"
  | "tailscale_error"
  | "tailscale_funnel_disabled"
  | "tailscale_public_url_missing";

export interface ChatGptPluginReadiness {
  ready: boolean;
  can_manage_remote_access: boolean;
  owner_password_configured: boolean;
  tailscale_installed: boolean;
  tailscale_connected: boolean;
  tailscale_state: string;
  tailscale_funnel_enabled: boolean;
  public_url: string | null;
  mcp_url: string | null;
  blocking_reason: ChatGptPluginBlockingReason | null;
  message: string;
}

export interface GroupChatSnapshot {
  room: GroupChatRoom;
  participants: GroupChatParticipant[];
  messages: GroupChatMessage[];
  latest_seq: number;
  has_more: boolean;
  turn_cap_reached: boolean;
  mcp_url: string;
  public_url?: string | null;
  plugin_readiness?: ChatGptPluginReadiness | null;
}

/** The private chat with one external agent, as listed in the sidebar. */
export interface GroupChatDirectChat {
  participant: GroupChatParticipant;
  room_id: string | null;
  latest_seq: number;
  last_message_at: string | null;
}

/** Most recently active private chats first; chats with no messages follow by name. */
export function sortDirectChats(chats: GroupChatDirectChat[]): GroupChatDirectChat[] {
  return [...chats].sort((a, b) => {
    if (a.last_message_at && b.last_message_at) return b.last_message_at.localeCompare(a.last_message_at);
    if (a.last_message_at) return -1;
    if (b.last_message_at) return 1;
    return a.participant.display_name.localeCompare(b.participant.display_name);
  });
}

export interface GroupChatCreateParticipantResponse {
  participant: GroupChatParticipant;
  bearer_token: string;
  mcp_url: string;
}

export interface GroupChatUpdateParticipantResponse {
  participant: GroupChatParticipant;
  bearer_token: string | null;
  mcp_url: string | null;
}

export interface GroupChatUserMessageResponse {
  message: GroupChatMessage;
  room: GroupChatRoom;
  effective_handoff_to_participant_ids: string[];
  turn_cap_reached: boolean;
  handoff_suppressed: boolean;
  idempotent_replay: boolean;
}

export interface ActiveMention {
  start: number;
  end: number;
  query: string;
}

export function isParticipantActive(participant: Pick<GroupChatParticipant, "enabled" | "revoked_at">): boolean {
  return participant.enabled && participant.revoked_at === null;
}

/** Find an `@query` token immediately preceding the cursor for autocomplete. */
export function findActiveMention(text: string, cursor: number): ActiveMention | null {
  const safeCursor = Math.max(0, Math.min(cursor, text.length));
  const before = text.slice(0, safeCursor);
  const match = /(?:^|[\s(])@([a-zA-Z0-9_-]{0,48})$/.exec(before);
  if (!match) return null;
  const query = match[1];
  const start = safeCursor - query.length - 1;
  return { start, end: safeCursor, query: query.toLowerCase() };
}

export function filterMentionCandidates(
  participants: GroupChatParticipant[],
  query: string,
): GroupChatParticipant[] {
  const needle = query.trim().toLowerCase();
  return participants.filter((participant) => {
    if (!isParticipantActive(participant)) return false;
    if (!needle) return true;
    return (
      participant.handle.toLowerCase().includes(needle) ||
      participant.display_name.toLowerCase().includes(needle)
    );
  });
}

export function applyMention(
  text: string,
  mention: ActiveMention,
  handle: string,
): { text: string; cursor: number } {
  const inserted = `@${handle} `;
  const next = text.slice(0, mention.start) + inserted + text.slice(mention.end);
  return { text: next, cursor: mention.start + inserted.length };
}

/** Resolve all active participant IDs tagged via chips or explicit `@handle` text mentions. */
export function resolveTaggedParticipantIds(
  text: string,
  selectedIds: string[],
  participants: GroupChatParticipant[],
): string[] {
  const activeById = new Map<string, GroupChatParticipant>();
  const activeByHandle = new Map<string, GroupChatParticipant>();
  for (const participant of participants) {
    if (!isParticipantActive(participant)) continue;
    activeById.set(participant.id, participant);
    activeByHandle.set(participant.handle.toLowerCase(), participant);
  }
  const ordered: string[] = [];
  const seen = new Set<string>();
  const push = (id: string) => {
    if (!seen.has(id) && activeById.has(id)) {
      seen.add(id);
      ordered.push(id);
    }
  };
  for (const id of selectedIds) push(id);
  const pattern = /(?:^|[\s(])@([a-zA-Z0-9][a-zA-Z0-9_-]{0,47})\b/g;
  for (const match of text.matchAll(pattern)) {
    const found = activeByHandle.get(match[1].toLowerCase());
    if (found) push(found.id);
  }
  return ordered;
}

/** One plain status per agent: Connected, Paused, Not connected or Removed. */
export function participantStatusBadge(
  participant: Pick<GroupChatParticipant, "push_status" | "last_seen_at">,
): { label: string; tone: StatusTone } {
  switch (participant.push_status) {
    case "built_in":
    case "active":
      return { label: "Connected", tone: "ok" };
    case "paused":
      return { label: "Paused", tone: "warn" };
    case "expired":
      return { label: "Not connected", tone: "warn" };
    case "error":
      return { label: "Not connected", tone: "problem" };
    case "revoked":
      return { label: "Removed", tone: "muted" };
    case "idle":
    default:
      return participant.last_seen_at
        ? { label: "Connected", tone: "ok" }
        : { label: "Not connected", tone: "muted" };
  }
}

/** The service's text about an agent's last problem, kept for **Details**; empty when nothing is wrong. */
export function participantProblem(
  participant: Pick<GroupChatParticipant, "push_status" | "push_status_detail">,
): string {
  return participant.push_status === "error" || participant.push_status === "expired"
    ? participant.push_status_detail
    : "";
}

/**
 * Who is asked to reply: everyone tagged, or else the main agent, unless the
 * person chose to send without asking anyone.
 */
export function replyTargets(tagged: string[], mainAgentId: string | null, noReply: boolean): string[] {
  if (tagged.length > 0) return tagged;
  return mainAgentId && !noReply ? [mainAgentId] : [];
}

/** "Kadan", "Kadan and Dot", "Kadan, Dot and Sol". */
export function joinNames(names: string[]): string {
  if (names.length <= 1) return names[0] ?? "";
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** The line under the message box saying who will reply. */
export function replyHint(names: string[]): string {
  return `${names.length > 0 ? joinNames(names) : "No one"} will be asked to reply.`;
}

export function formatLastSeen(value: string | null, now = new Date()): string {
  if (!value) return "Never connected";
  const then = new Date(value);
  if (Number.isNaN(then.getTime())) return "Recently";
  const seconds = Math.max(0, Math.round((now.getTime() - then.getTime()) / 1000));
  if (seconds < 45) return "Active just now";
  const ago = (count: number, unit: string) => `Last seen ${count} ${unit}${count === 1 ? "" : "s"} ago`;
  const minutes = Math.max(1, Math.round(seconds / 60));
  if (minutes < 60) return ago(minutes, "minute");
  const hours = Math.round(minutes / 60);
  if (hours < 24) return ago(hours, "hour");
  return ago(Math.round(hours / 24), "day");
}

/** The chip on a message whose handoff waited for the person. */
export const TURN_PAUSED = "Reply paused";

export function turnCapNotice(room: Pick<GroupChatRoom, "consecutive_agent_turns" | "max_consecutive_agent_turns">): string | null {
  if (room.consecutive_agent_turns < room.max_consecutive_agent_turns) return null;
  return `${TURN_PAUSED}. Send a message to continue.`;
}

/** Messages from the same sender this close together read as one block, like Discord or Slack. */
export const GROUP_GAP_MS = 7 * 60 * 1000;

export interface GroupChatRow {
  message: GroupChatMessage;
  /** First message of a sender block: shows the avatar and name. */
  startsBlock: boolean;
  /** Set on the first message of each calendar day. */
  dayLabel: string | null;
}

function senderKey(message: Pick<GroupChatMessage, "sender_kind" | "participant_id" | "sender_name">): string {
  return message.sender_kind === "user"
    ? "user"
    : `${message.sender_kind}:${message.participant_id ?? message.sender_name}`;
}

function dayKey(date: Date): string {
  return `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`;
}

export function dayLabel(date: Date, now = new Date()): string {
  const today = dayKey(now);
  const yesterday = new Date(now);
  yesterday.setDate(now.getDate() - 1);
  if (dayKey(date) === today) return "Today";
  if (dayKey(date) === dayKey(yesterday)) return "Yesterday";
  return date.toLocaleDateString(undefined, {
    weekday: "long",
    month: "long",
    day: "numeric",
    ...(date.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
}

export function groupChatRows(messages: GroupChatMessage[], now = new Date()): GroupChatRow[] {
  let previous: GroupChatMessage | null = null;
  return messages.map((message) => {
    const at = new Date(message.created_at);
    const before = previous ? new Date(previous.created_at) : null;
    const newDay = !before || dayKey(at) !== dayKey(before);
    const startsBlock =
      newDay ||
      !!message.reply_to_message_id ||
      !previous ||
      senderKey(previous) !== senderKey(message) ||
      at.getTime() - (before?.getTime() ?? 0) > GROUP_GAP_MS;
    previous = message;
    return { message, startsBlock, dayLabel: newDay ? dayLabel(at, now) : null };
  });
}

/** How long a tagged agent counts as replying before Kadan stops saying so. */
export const REPLYING_WINDOW_MS = 5 * 60 * 1000;

/** True while the latest hand-off to this participant is recent and it has not answered since. */
export function isAwaitingReply(
  messages: Pick<GroupChatMessage, "participant_id" | "handoff_to_participant_ids" | "handoff_suppressed" | "created_at">[],
  participantId: string,
  now = Date.now(),
): boolean {
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index];
    if (message.participant_id === participantId) return false;
    if (!message.handoff_suppressed && message.handoff_to_participant_ids.includes(participantId)) {
      return now - new Date(message.created_at).getTime() < REPLYING_WINDOW_MS;
    }
  }
  return false;
}

/** One line of a message for reply previews. */
export function messageSnippet(content: string, max = 90): string {
  const line = content.replace(/\s+/g, " ").trim();
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

export const CHATGPT_PLUGIN_DOWNLOAD_HREF = "/kadan/api/group-chat/chatgpt-plugin.zip";

/** The wake-up message as people see it in the Connect ChatGPT steps. */
export const CHATGPT_WAKEUP_MESSAGE =
  "Please set up automatic replies in Kadan. Reply whenever I message you in our private chat or tag you in Group Chat. Keep automatic replies on.";

/** What the Copy button puts on the clipboard: the visible message plus the event name ChatGPT subscribes to. */
export const CHATGPT_DOT_WAKEUP_PROMPT = `${CHATGPT_WAKEUP_MESSAGE}\n\nUse your Kadan Group Chat connection to subscribe to \`group_chat.turn_requested\` and renew it automatically.`;

/** Screens in the guided Connect ChatGPT dialog. */
export const CHATGPT_SETUP_STEPS = 4;

export interface PluginReadinessChecklistItem {
  id: "password" | "tailscale" | "funnel";
  label: string;
  done: boolean;
}

export interface PluginReadinessSummary {
  ready: boolean;
  checking: boolean;
  canManage: boolean;
  badgeLabel: string;
  badgeTone: "ok" | "warn" | "muted";
  /** One plain line for the Connect ChatGPT block. */
  detail: string;
  actionLabel: string;
  /** What each part of remote access reports, shown only under Details. */
  checklist: PluginReadinessChecklistItem[];
  /** The service's own explanation, shown only under Details. */
  serviceMessage: string;
}

const NOT_SET_UP = "Access from other devices isn't set up yet.";

function readinessChecklist(readiness: ChatGptPluginReadiness | null | undefined): PluginReadinessChecklistItem[] {
  return [
    { id: "password", label: "Kadan password set", done: !!readiness?.owner_password_configured },
    { id: "tailscale", label: "Tailscale connected", done: !!readiness?.tailscale_connected },
    { id: "funnel", label: "My devices and apps I connect", done: !!readiness?.tailscale_funnel_enabled },
  ];
}

/** Plain readiness for Connect ChatGPT: one line, one Set up button, and the details behind Details. */
export function pluginReadinessSummary(
  readiness: ChatGptPluginReadiness | null | undefined,
): PluginReadinessSummary {
  const checklist = readinessChecklist(readiness);
  if (!readiness) {
    return {
      ready: false,
      checking: true,
      canManage: false,
      badgeLabel: "Checking…",
      badgeTone: "muted",
      detail: "Checking access for ChatGPT…",
      actionLabel: "Set up",
      checklist,
      serviceMessage: "",
    };
  }

  if (readiness.ready && readiness.public_url && readiness.mcp_url) {
    return {
      ready: true,
      checking: false,
      canManage: readiness.can_manage_remote_access,
      badgeLabel: "Ready",
      badgeTone: "ok",
      detail: "Add Kadan to ChatGPT in 4 steps.",
      actionLabel: "Set up",
      checklist,
      serviceMessage: readiness.message || "",
    };
  }

  const canManage = readiness.can_manage_remote_access;
  const started = readiness.owner_password_configured || readiness.tailscale_connected || readiness.tailscale_funnel_enabled;
  return {
    ready: false,
    checking: false,
    canManage,
    badgeLabel: "Setup needed",
    badgeTone: "warn",
    detail: canManage ? NOT_SET_UP : `${NOT_SET_UP} Set it up on the computer running Kadan.`,
    actionLabel: started ? "Finish setup" : "Set up",
    checklist,
    serviceMessage: readiness.message || "",
  };
}
