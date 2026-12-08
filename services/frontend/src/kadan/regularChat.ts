import { agentPath, api, ApiError, resolveKadanApiUrl } from "./api";
import type { ChatStatus } from "./agentRuns";
import type { Status } from "./types";

export const REGULAR_CHAT_DEFAULT_TITLE = "New chat";
export const REGULAR_CHAT_PAGE_SIZE = 30;
export const REGULAR_CHAT_MESSAGE_PAGE_SIZE = 100;

export const REGULAR_CHAT_STARTERS = [
  "Explain a concept step by step",
  "Summarize notes or a document",
  "Help me draft a clear email",
  "Compare two options with pros and cons",
];

export interface RegularChatSourceLink {
  label: string;
  url: string;
}

export interface RegularChatThread {
  id: string;
  agent_key: string;
  conversation_scope: "regular_chat";
  title: string;
  external_source: string | null;
  external_id: string | null;
  memory_cursor: string | null;
  memory_cursor_seq: number;
  message_count: number;
  last_message_at: string | null;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface RegularChatThreadPage {
  items: RegularChatThread[];
  total: number;
  has_more: boolean;
  next_cursor: string | null;
}

export interface RegularChatAttachment {
  id: string;
  title: string;
  filename: string;
  media_type: string;
  size_bytes: number;
  is_image: boolean;
  content_url: string;
  available: boolean;
}

export interface RegularChatMessage {
  id: string;
  thread_id: string;
  agent_key: string;
  seq: number;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  attachment_ids: string[];
  attachments: RegularChatAttachment[];
  sources: RegularChatSourceLink[];
  external_id: string | null;
}

export type RegularChatTurnStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export interface RegularChatTurn {
  id: string;
  agent_key: string;
  thread_id: string;
  user_message_id: string;
  conversation_scope: "regular_chat";
  persona_mode: "neutral";
  auto_title: boolean;
  status: RegularChatTurnStatus;
  worker_id: string | null;
  assistant_content: string;
  assistant_message_id: string | null;
  sources: RegularChatSourceLink[];
  title_suggestion: string | null;
  error: string | null;
  error_code: string | null;
  events_url: string;
  created_at: string;
  updated_at: string;
}

export interface RegularChatThreadDetail {
  thread: RegularChatThread;
  messages: RegularChatMessage[];
  total: number;
  latest_seq: number;
  has_more: boolean;
  next_after_seq: number | null;
  next_before_seq: number | null;
  active_turn: RegularChatTurn | null;
}

export type RegularChatStreamEvent =
  | {
      id: number;
      event: "message_saved";
      data: {
        turn_id: string;
        thread: RegularChatThread;
        message: RegularChatMessage;
      };
    }
  | {
      id: number;
      event: "turn_started";
      data: {
        turn_id: string;
        thread_id: string;
        agent_key: string;
        conversation_scope: "regular_chat";
        persona_mode: "neutral";
        auto_title: boolean;
      };
    }
  | {
      id: number;
      event: "delta";
      data: {
        turn_id: string;
        delta: string;
      };
    }
  | {
      id: number;
      event: "sources";
      data: {
        turn_id: string;
        sources: RegularChatSourceLink[];
      };
    }
  | {
      id: number;
      event: "title_updated";
      data: {
        turn_id: string;
        thread_id: string;
        title: string;
        thread?: RegularChatThread;
      };
    }
  | {
      id: number;
      event: "turn_completed";
      data: {
        turn: RegularChatTurn;
        thread: RegularChatThread;
        message: RegularChatMessage;
      };
    }
  | {
      id: number;
      event: "turn_failed";
      data: {
        turn_id: string;
        error: string;
        code: string;
        turn?: RegularChatTurn;
      };
    }
  | {
      id: number;
      event: "turn_cancelled";
      data: {
        turn_id: string;
        turn?: RegularChatTurn;
      };
    };

export interface RegularChatListState {
  items: RegularChatThread[];
  total: number;
  hasMore: boolean;
  nextCursor: string | null;
}

export const EMPTY_REGULAR_CHATS: RegularChatListState = {
  items: [],
  total: 0,
  hasMore: false,
  nextCursor: null,
};

export interface RegularChatStreamState {
  thread: RegularChatThread | null;
  messages: RegularChatMessage[];
  activeTurnId: string | null;
  turnStatus: "idle" | RegularChatTurnStatus;
  streamingContent: string;
  streamingSources: RegularChatSourceLink[];
  turnError: string | null;
  turnErrorCode: string | null;
  lastEventId: number;
}

export function createInitialStreamState(
  detail?: RegularChatThreadDetail | null,
): RegularChatStreamState {
  const active = detail?.active_turn ?? null;
  const activeRunning = active && (active.status === "queued" || active.status === "running");
  return {
    thread: detail?.thread ?? null,
    messages: detail ? mergeRegularChatMessages([], detail.messages) : [],
    activeTurnId: activeRunning ? active.id : null,
    turnStatus: activeRunning ? active.status : "idle",
    streamingContent: activeRunning ? active.assistant_content : "",
    streamingSources: activeRunning ? active.sources : [],
    turnError: null,
    turnErrorCode: null,
    lastEventId: 0,
  };
}

/** Resolve a Kadan API relative path or server-returned `/api/agents/...` URL against the active target. */
export function resolveRegularChatUrl(urlOrPath: string): string {
  if (
    /^https?:\/\//i.test(urlOrPath) ||
    urlOrPath.startsWith("/kadan/api/") ||
    urlOrPath.startsWith("/__kadan_local__/")
  ) {
    return urlOrPath;
  }
  const normalized = urlOrPath.startsWith("/api/") ? urlOrPath.slice(4) : urlOrPath;
  return resolveKadanApiUrl(normalized);
}

/** Activity timestamp used for newest-first sidebar ordering. */
export function regularChatActivityAt(thread: Pick<RegularChatThread, "last_message_at" | "updated_at" | "created_at">): string {
  return thread.last_message_at || thread.updated_at || thread.created_at;
}

export function sortRegularChatsDesc(items: readonly RegularChatThread[]): RegularChatThread[] {
  return [...items].sort((a, b) => {
    const activity = regularChatActivityAt(b).localeCompare(regularChatActivityAt(a));
    if (activity !== 0) return activity;
    const updated = b.updated_at.localeCompare(a.updated_at);
    if (updated !== 0) return updated;
    return b.id.localeCompare(a.id);
  });
}

export function upsertRegularChat(
  items: readonly RegularChatThread[],
  thread: RegularChatThread,
): RegularChatThread[] {
  const without = items.filter((item) => item.id !== thread.id);
  return sortRegularChatsDesc([thread, ...without]);
}

export function removeRegularChat(
  items: readonly RegularChatThread[],
  threadId: string,
): RegularChatThread[] {
  return items.filter((item) => item.id !== threadId);
}

export function appendRegularChatsPage(
  previous: RegularChatListState,
  page: RegularChatThreadPage,
): RegularChatListState {
  const byId = new Map<string, RegularChatThread>();
  for (const item of previous.items) byId.set(item.id, item);
  for (const item of page.items) byId.set(item.id, item);
  return {
    items: Array.from(byId.values()),
    total: page.total,
    hasMore: page.has_more,
    nextCursor: page.next_cursor,
  };
}

export function mergeRegularChatMessages(
  existing: readonly RegularChatMessage[],
  incoming: readonly RegularChatMessage[],
): RegularChatMessage[] {
  const byId = new Map<string, RegularChatMessage>();
  for (const message of existing) byId.set(message.id, message);
  for (const message of incoming) byId.set(message.id, message);
  return Array.from(byId.values()).sort((a, b) => {
    if (a.seq !== b.seq) return a.seq - b.seq;
    const created = a.created_at.localeCompare(b.created_at);
    if (created !== 0) return created;
    return a.id.localeCompare(b.id);
  });
}

export function applyRegularChatEvent(
  state: RegularChatStreamState,
  event: RegularChatStreamEvent,
): RegularChatStreamState {
  const lastEventId = Math.max(state.lastEventId, event.id || 0);
  switch (event.event) {
    case "message_saved":
      return {
        ...state,
        thread: event.data.thread,
        messages: mergeRegularChatMessages(state.messages, [event.data.message]),
        activeTurnId: event.data.turn_id,
        turnStatus: state.turnStatus === "running" ? "running" : "queued",
        turnError: null,
        turnErrorCode: null,
        lastEventId,
      };
    case "turn_started":
      return {
        ...state,
        activeTurnId: event.data.turn_id,
        turnStatus: "running",
        turnError: null,
        turnErrorCode: null,
        lastEventId,
      };
    case "delta":
      return {
        ...state,
        activeTurnId: event.data.turn_id,
        turnStatus: "running",
        streamingContent: state.streamingContent + event.data.delta,
        turnError: null,
        turnErrorCode: null,
        lastEventId,
      };
    case "sources":
      return {
        ...state,
        activeTurnId: event.data.turn_id,
        streamingSources: event.data.sources,
        lastEventId,
      };
    case "title_updated": {
      const nextThread =
        event.data.thread ??
        (state.thread ? { ...state.thread, title: event.data.title } : null);
      return {
        ...state,
        thread: nextThread,
        lastEventId,
      };
    }
    case "turn_completed":
      return {
        ...state,
        thread: event.data.thread,
        messages: mergeRegularChatMessages(state.messages, [event.data.message]),
        activeTurnId: null,
        turnStatus: "completed",
        streamingContent: "",
        streamingSources: [],
        turnError: null,
        turnErrorCode: null,
        lastEventId,
      };
    case "turn_failed":
      return {
        ...state,
        activeTurnId: null,
        turnStatus: "failed",
        streamingContent: "",
        streamingSources: [],
        turnError: event.data.error,
        turnErrorCode: event.data.code,
        lastEventId,
      };
    case "turn_cancelled":
      return {
        ...state,
        activeTurnId: null,
        turnStatus: "cancelled",
        streamingContent: "",
        streamingSources: [],
        turnError: null,
        turnErrorCode: null,
        lastEventId,
      };
  }
}

const KNOWN_SSE_EVENTS = new Set<RegularChatStreamEvent["event"]>([
  "message_saved",
  "turn_started",
  "delta",
  "sources",
  "title_updated",
  "turn_completed",
  "turn_failed",
  "turn_cancelled",
]);

/**
 * Incrementally parses SSE frames from a text buffer, returning complete events
 * and any trailing incomplete fragment.
 */
export function parseSseChunk(buffer: string): {
  frames: RegularChatStreamEvent[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const frames: RegularChatStreamEvent[] = [];

  for (const block of blocks) {
    if (!block.trim()) continue;
    let id = 0;
    let eventName = "";
    const dataLines: string[] = [];
    for (const rawLine of block.split("\n")) {
      if (!rawLine || rawLine.startsWith(":")) continue;
      const colon = rawLine.indexOf(":");
      const field = colon === -1 ? rawLine : rawLine.slice(0, colon);
      let value = colon === -1 ? "" : rawLine.slice(colon + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "id") {
        const parsed = Number.parseInt(value, 10);
        if (Number.isFinite(parsed) && parsed >= 0) id = parsed;
      } else if (field === "event") {
        eventName = value.trim();
      } else if (field === "data") {
        dataLines.push(value);
      }
    }
    if (!eventName || !KNOWN_SSE_EVENTS.has(eventName as RegularChatStreamEvent["event"])) {
      continue;
    }
    if (!dataLines.length) continue;
    try {
      const data = JSON.parse(dataLines.join("\n"));
      frames.push({
        id,
        event: eventName as RegularChatStreamEvent["event"],
        data,
      } as RegularChatStreamEvent);
    } catch {
      // Ignore malformed JSON payloads without tearing down the stream.
    }
  }
  return { frames, remainder };
}

/** Format a thread's recent activity timestamp in short, plain language. */
export function formatRegularChatTimestamp(
  iso: string | null | undefined,
  nowMs = Date.now(),
): string {
  if (!iso) return "";
  const date = new Date(iso);
  const ms = date.getTime();
  if (!Number.isFinite(ms)) return "";
  const diffSec = Math.max(0, Math.round((nowMs - ms) / 1000));
  if (diffSec < 60) return "Just now";
  const diffMin = Math.round(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const now = new Date(nowMs);
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfDate = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  const days = Math.round((startOfToday - startOfDate) / 86_400_000);
  if (days === 0) {
    return date.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  }
  if (days === 1) return "Yesterday";
  if (days > 1 && days < 7) {
    return date.toLocaleDateString(undefined, { weekday: "short" });
  }
  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    ...(date.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
}

export function formatThreadSourceLabel(externalSource: string | null | undefined): string | null {
  if (!externalSource) return null;
  const lower = externalSource.trim().toLowerCase();
  if (!lower) return null;
  if (lower === "chatgpt") return "ChatGPT";
  return externalSource.trim();
}

/** Plain, neutral readiness status for Regular Chat (never mentions a companion persona). */
export function regularChatReadinessStatus(status: Status | null): ChatStatus | null {
  if (!status) return null;
  if (status.tsuchi.state !== "ready") {
    return {
      tone: "warn",
      text: "Storage isn't available right now.",
      fix: "advanced",
    };
  }
  if (status.hikari.state === "model_required") {
    if (status.hikari.download_state === "downloading") {
      const done = status.hikari.downloaded_bytes;
      const total = status.hikari.total_bytes;
      return {
        tone: "busy",
        text: "Downloading the chat AI model…",
        fix: "progress",
        ...(typeof done === "number" && typeof total === "number" && total > 0
          ? { progress: { done, total } }
          : {}),
      };
    }
    const underway =
      status.hikari.download_state === "failed" ||
      status.hikari.download_state === "cancelled" ||
      status.hikari.download_state === "cancelling";
    return underway
      ? {
          tone: "warn",
          text: "The chat AI model didn't finish downloading.",
          fix: "finish-setup",
        }
      : {
          tone: "warn",
          text: "Download an AI model to start chatting.",
          fix: "set-up",
        };
  }
  if (status.hikari.state !== "ready") {
    return {
      tone: "warn",
      text: "AI models aren't running right now.",
      fix: "ai-models",
    };
  }
  return null;
}

// ── HTTP & SSE API calls ─────────────────────────────────────────────────────

export function listRegularChats(
  agentKey: string,
  options?: {
    q?: string;
    limit?: number;
    offset?: number;
    cursor?: string | null;
  },
): Promise<RegularChatThreadPage> {
  const params = new URLSearchParams();
  if (options?.q?.trim()) params.set("q", options.q.trim());
  if (typeof options?.limit === "number") params.set("limit", String(options.limit));
  if (options?.cursor) {
    params.set("cursor", options.cursor);
  } else if (typeof options?.offset === "number" && options.offset > 0) {
    params.set("offset", String(options.offset));
  }
  const qs = params.toString();
  return api<RegularChatThreadPage>(`${agentPath(agentKey)}/chats${qs ? `?${qs}` : ""}`);
}

export function createRegularChat(
  agentKey: string,
  input?: { id?: string; title?: string },
): Promise<RegularChatThread> {
  const payload: Record<string, string> = {};
  if (input?.id) payload.id = input.id;
  if (input?.title?.trim()) payload.title = input.title.trim();
  return api<RegularChatThread>(`${agentPath(agentKey)}/chats`, payload, "POST");
}

export function getRegularChat(
  agentKey: string,
  threadId: string,
  options?: {
    after_seq?: number;
    before_seq?: number;
    offset?: number;
    limit?: number;
  },
): Promise<RegularChatThreadDetail> {
  const params = new URLSearchParams();
  if (typeof options?.after_seq === "number") params.set("after_seq", String(options.after_seq));
  if (typeof options?.before_seq === "number") params.set("before_seq", String(options.before_seq));
  if (typeof options?.offset === "number") params.set("offset", String(options.offset));
  if (typeof options?.limit === "number") params.set("limit", String(options.limit));
  const qs = params.toString();
  return api<RegularChatThreadDetail>(
    `${agentPath(agentKey)}/chats/${encodeURIComponent(threadId)}${qs ? `?${qs}` : ""}`,
  );
}

export function renameRegularChat(
  agentKey: string,
  threadId: string,
  title: string,
  expectedVersion?: number,
): Promise<RegularChatThread> {
  const payload: { title: string; expected_version?: number } = { title: title.trim() };
  if (typeof expectedVersion === "number") payload.expected_version = expectedVersion;
  return api<RegularChatThread>(
    `${agentPath(agentKey)}/chats/${encodeURIComponent(threadId)}`,
    payload,
    "PATCH",
  );
}

export function deleteRegularChat(
  agentKey: string,
  threadId: string,
  expectedVersion?: number,
): Promise<void> {
  const qs =
    typeof expectedVersion === "number"
      ? `?expected_version=${encodeURIComponent(String(expectedVersion))}`
      : "";
  return api<void>(
    `${agentPath(agentKey)}/chats/${encodeURIComponent(threadId)}${qs}`,
    undefined,
    "DELETE",
  );
}

export function cancelRegularChatTurn(
  agentKey: string,
  threadId: string,
  turnId: string,
): Promise<RegularChatTurn> {
  return api<RegularChatTurn>(
    `${agentPath(agentKey)}/chats/${encodeURIComponent(threadId)}/turns/${encodeURIComponent(turnId)}/cancel`,
    {},
    "POST",
  );
}

async function consumeSseResponse(
  response: Response,
  onEvent: (event: RegularChatStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    const code = typeof errorBody.code === "string" ? errorBody.code : undefined;
    if (
      response.status === 401 &&
      (code === "auth_required" || code === "auth_not_configured") &&
      typeof window !== "undefined"
    ) {
      window.dispatchEvent(new CustomEvent("kadan:auth-required"));
    }
    throw new ApiError(
      typeof errorBody.detail === "string"
        ? errorBody.detail
        : response.statusText || "Request failed",
      response.status,
      code,
    );
  }
  const body = response.body;
  if (!body) {
    const text = await response.text();
    const { frames } = parseSseChunk(`${text}\n\n`);
    for (const frame of frames) onEvent(frame);
    return;
  }
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      if (signal?.aborted) break;
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parsed = parseSseChunk(buffer);
      buffer = parsed.remainder;
      for (const frame of parsed.frames) {
        onEvent(frame);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      const parsed = parseSseChunk(`${buffer}\n\n`);
      for (const frame of parsed.frames) onEvent(frame);
    }
  } finally {
    reader.releaseLock();
  }
}

export async function streamRegularChatMessage(
  agentKey: string,
  threadId: string,
  input: {
    message_id?: string;
    content: string;
    attachment_ids?: string[];
    expected_version?: number;
    auto_title?: boolean;
  },
  handlers: {
    onEvent: (event: RegularChatStreamEvent) => void;
    signal?: AbortSignal;
  },
): Promise<void> {
  const url = resolveKadanApiUrl(
    `${agentPath(agentKey)}/chats/${encodeURIComponent(threadId)}/messages/stream`,
  );
  const payload: Record<string, unknown> = {
    content: input.content,
    attachment_ids: input.attachment_ids ?? [],
    auto_title: input.auto_title ?? true,
    trigger_reply: true,
  };
  if (input.message_id) payload.message_id = input.message_id;
  if (typeof input.expected_version === "number") {
    payload.expected_version = input.expected_version;
  }
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(payload),
      signal: handlers.signal,
    });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError((error as Error).message || "Network request failed", 0, "network");
  }
  await consumeSseResponse(response, handlers.onEvent, handlers.signal);
}

export async function subscribeRegularChatEvents(
  agentKey: string,
  threadId: string,
  options: {
    turnId?: string;
    afterEventId?: number;
    signal?: AbortSignal;
    onEvent: (event: RegularChatStreamEvent) => void;
  },
): Promise<void> {
  const params = new URLSearchParams();
  if (options.turnId) params.set("turn_id", options.turnId);
  if (typeof options.afterEventId === "number" && options.afterEventId > 0) {
    params.set("after_event_id", String(options.afterEventId));
  }
  const qs = params.toString();
  const url = resolveKadanApiUrl(
    `${agentPath(agentKey)}/chats/${encodeURIComponent(threadId)}/events${qs ? `?${qs}` : ""}`,
  );
  const headers: Record<string, string> = { Accept: "text/event-stream" };
  if (typeof options.afterEventId === "number" && options.afterEventId > 0) {
    headers["Last-Event-ID"] = String(options.afterEventId);
  }
  let response: Response;
  try {
    response = await fetch(url, {
      method: "GET",
      headers,
      signal: options.signal,
    });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError((error as Error).message || "Network request failed", 0, "network");
  }
  await consumeSseResponse(response, options.onEvent, options.signal);
}
