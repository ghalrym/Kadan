import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { ArrowDown, ArrowUpRight, Check, Pencil, Plus, Trash2, X } from "lucide-react";
import ActionMenu from "./ActionMenu";
import { ATTACH_TITLE, ChatAttachments } from "./attachments";
import AttachmentPicker from "./AttachmentPicker";
import ChatComposer from "./ChatComposer";
import ChatStatusLine from "./ChatStatusLine";
import ConfirmDialog from "./ConfirmDialog";
import Markdown from "./Markdown";
import ProblemMessage from "./ProblemMessage";
import {
  applyRegularChatEvent,
  cancelRegularChatTurn,
  createInitialStreamState,
  createRegularChat,
  deleteRegularChat,
  formatThreadSourceLabel,
  getRegularChat,
  mergeRegularChatMessages,
  REGULAR_CHAT_DEFAULT_TITLE,
  REGULAR_CHAT_MESSAGE_PAGE_SIZE,
  REGULAR_CHAT_STARTERS,
  regularChatReadinessStatus,
  renameRegularChat,
  resolveRegularChatUrl,
  streamRegularChatMessage,
  subscribeRegularChatEvents,
  type RegularChatAttachment,
  type RegularChatMessage,
  type RegularChatSourceLink,
  type RegularChatStreamEvent,
  type RegularChatStreamState,
  type RegularChatThread,
} from "./regularChat";
import type { SettingsSectionId } from "./settings/sections";
import type { Status } from "./types";
import { Loading, Notice } from "./ui";
import { randomUuid } from "./uuid";

export interface RegularChatViewProps {
  agentKey: string;
  threadId: string | null;
  status: Status | null;
  initialThread?: RegularChatThread | null;
  onThreadCreated: (thread: RegularChatThread) => void;
  onThreadUpdated: (thread: RegularChatThread) => void;
  onThreadDeleted: (threadId: string) => void;
  onNewChat: () => void;
  onOpenSettings: (section: SettingsSectionId) => void;
}

const BREAK_MS = 30 * 60 * 1000;
const NEAR_LATEST = 80;

function breakLabel(value: string): string {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "";
  const now = new Date();
  const time = date
    .toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", hour12: true })
    .toLowerCase();
  const days = Math.round(
    (new Date(now).setHours(0, 0, 0, 0) - new Date(date).setHours(0, 0, 0, 0)) / 86_400_000,
  );
  if (days === 0) return time;
  if (days === 1) return `Yesterday · ${time}`;
  if (days < 7) return `${date.toLocaleDateString(undefined, { weekday: "long" })} · ${time}`;
  return `${date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    ...(date.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  })} · ${time}`;
}

function stamp(value: string): string {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "";
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function MessageAttachmentView({ attachment }: { attachment: RegularChatAttachment }) {
  const [failed, setFailed] = useState(false);
  if (!attachment.available || failed) {
    return (
      <span className="attachment-link is-unavailable">
        {attachment.title || attachment.filename || "Attachment"} (unavailable)
      </span>
    );
  }
  const url = resolveRegularChatUrl(attachment.content_url);
  if (attachment.is_image) {
    return (
      <a className="message-image" href={url} target="_blank" rel="noreferrer">
        <img
          src={url}
          alt={attachment.title || attachment.filename}
          loading="lazy"
          onError={() => setFailed(true)}
        />
      </a>
    );
  }
  return (
    <a className="attachment-link" href={`${url}?download=true`}>
      {attachment.title || attachment.filename}
      <ArrowUpRight size={12} aria-hidden="true" />
    </a>
  );
}

function SourcesFooter({ sources }: { sources: readonly RegularChatSourceLink[] }) {
  if (!sources.length) return null;
  return (
    <footer className="regular-chat-sources" aria-label="Sources">
      {sources.map((source) => (
        <a
          key={`${source.url}:${source.label}`}
          className="regular-chat-source-link"
          href={source.url}
          target="_blank"
          rel="noreferrer"
        >
          <span>{source.label || source.url}</span>
          <ArrowUpRight size={12} aria-hidden="true" />
        </a>
      ))}
    </footer>
  );
}

/**
 * Neutral, ChatGPT-style multi-thread chat view.
 * Intentionally has no agent pet stage, companion persona framing, or roleplay chrome.
 */
export default function RegularChatView({
  agentKey,
  threadId,
  status,
  initialThread = null,
  onThreadCreated,
  onThreadUpdated,
  onThreadDeleted,
  onNewChat,
  onOpenSettings,
}: RegularChatViewProps) {
  const [streamState, setStreamState] = useState<RegularChatStreamState>(() => ({
    ...createInitialStreamState(null),
    thread: initialThread,
  }));
  const [loading, setLoading] = useState(Boolean(threadId));
  const [loadError, setLoadError] = useState<unknown>("");
  const [hasEarlier, setHasEarlier] = useState(false);
  const [nextBeforeSeq, setNextBeforeSeq] = useState<number | null>(null);
  const [loadingEarlier, setLoadingEarlier] = useState(false);

  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [sendError, setSendError] = useState<unknown>("");
  const [attachmentError, setAttachmentError] = useState<unknown>("");
  const [outgoing, setOutgoing] = useState<RegularChatMessage | null>(null);

  const [renaming, setRenaming] = useState(false);
  const [renameDraft, setRenameDraft] = useState("");
  const [renameSaving, setRenameSaving] = useState(false);
  const [renameError, setRenameError] = useState<unknown>("");
  const [confirmDelete, setConfirmDelete] = useState(false);

  const [, redrawAttachments] = useState(0);
  const attachmentScope = threadId ?? "regular-chat-new";
  const [attachments] = useState(
    () =>
      new ChatAttachments(
        agentKey,
        `regular.${attachmentScope}`,
        typeof sessionStorage !== "undefined"
          ? sessionStorage
          : { getItem: () => null, setItem() {}, removeItem() {} },
        () => redrawAttachments((value) => value + 1),
      ),
  );

  useEffect(() => {
    attachments.start();
    return () => attachments.stop();
  }, [attachments]);

  const activeThreadRef = useRef<RegularChatThread | null>(streamState.thread);
  const activeThreadIdRef = useRef<string | null>(streamState.thread?.id ?? threadId);

  const streamAbortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);
  const callbacksRef = useRef({
    onThreadCreated,
    onThreadUpdated,
    onThreadDeleted,
  });
  useEffect(() => {
    activeThreadRef.current = streamState.thread;
    activeThreadIdRef.current = streamState.thread?.id ?? threadId;
    callbacksRef.current = { onThreadCreated, onThreadUpdated, onThreadDeleted };
  });

  const messagesRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const followLatestRef = useRef(true);
  const [away, setAway] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      streamAbortRef.current?.abort();
      streamAbortRef.current = null;
    };
  }, []);

  const handleStreamEvent = useCallback((event: RegularChatStreamEvent) => {
    if (!mountedRef.current) return;
    setStreamState((prev) => applyRegularChatEvent(prev, event));
    if (event.event === "message_saved") {
      setOutgoing(null);
      activeThreadRef.current = event.data.thread;
      activeThreadIdRef.current = event.data.thread.id;
      callbacksRef.current.onThreadUpdated(event.data.thread);
    } else if (event.event === "title_updated") {
      if (event.data.thread) {
        activeThreadRef.current = event.data.thread;
        callbacksRef.current.onThreadUpdated(event.data.thread);
      } else if (activeThreadRef.current) {
        const updated = { ...activeThreadRef.current, title: event.data.title };
        activeThreadRef.current = updated;
        callbacksRef.current.onThreadUpdated(updated);
      }
    } else if (event.event === "turn_completed") {
      activeThreadRef.current = event.data.thread;
      callbacksRef.current.onThreadUpdated(event.data.thread);
    }
  }, []);

  const attachActiveTurn = useCallback(
    async (targetThreadId: string, turnId: string, afterEventId = 0) => {
      streamAbortRef.current?.abort();
      const controller = new AbortController();
      streamAbortRef.current = controller;
      let sawTerminal = false;
      let latestId = afterEventId;
      // Replaying from 0 rebuilds streamed deltas cleanly without doubling existing text.
      if (afterEventId === 0) {
        setStreamState((prev) => ({
          ...prev,
          activeTurnId: turnId,
          streamingContent: "",
          streamingSources: [],
        }));
      }
      try {
        await subscribeRegularChatEvents(agentKey, targetThreadId, {
          turnId,
          afterEventId,
          signal: controller.signal,
          onEvent: (event) => {
            latestId = Math.max(latestId, event.id || 0);
            if (
              event.event === "turn_completed" ||
              event.event === "turn_failed" ||
              event.event === "turn_cancelled"
            ) {
              sawTerminal = true;
            }
            handleStreamEvent(event);
          },
        });
      } catch (error) {
        if ((error as Error)?.name === "AbortError" || !mountedRef.current) return;
        // Turn may have finished between initial GET and SSE attach: refresh thread detail.
        try {
          const refreshed = await getRegularChat(agentKey, targetThreadId, {
            limit: REGULAR_CHAT_MESSAGE_PAGE_SIZE,
          });
          if (!mountedRef.current) return;
          setStreamState(createInitialStreamState(refreshed));
          activeThreadRef.current = refreshed.thread;
          callbacksRef.current.onThreadUpdated(refreshed.thread);
          return;
        } catch {
          if (mountedRef.current) setSendError(error);
          return;
        }
      } finally {
        if (streamAbortRef.current === controller) {
          streamAbortRef.current = null;
        }
      }
      if (!sawTerminal && !controller.signal.aborted && mountedRef.current) {
        try {
          const refreshed = await getRegularChat(agentKey, targetThreadId, {
            limit: REGULAR_CHAT_MESSAGE_PAGE_SIZE,
          });
          if (!mountedRef.current) return;
          setStreamState(createInitialStreamState(refreshed));
          activeThreadRef.current = refreshed.thread;
          callbacksRef.current.onThreadUpdated(refreshed.thread);
        } catch {
          // Keep currently visible state on transient reconnect error.
        }
      }
    },
    [agentKey, handleStreamEvent],
  );

  const loadThread = useCallback(
    async (targetId: string) => {
      setLoading(true);
      setLoadError("");
      try {
        const detail = await getRegularChat(agentKey, targetId, {
          limit: REGULAR_CHAT_MESSAGE_PAGE_SIZE,
        });
        if (!mountedRef.current) return;
        setStreamState(createInitialStreamState(detail));
        activeThreadRef.current = detail.thread;
        activeThreadIdRef.current = detail.thread.id;
        setHasEarlier(detail.has_more);
        setNextBeforeSeq(detail.next_before_seq);
        callbacksRef.current.onThreadUpdated(detail.thread);
        if (
          detail.active_turn &&
          (detail.active_turn.status === "queued" || detail.active_turn.status === "running")
        ) {
          void attachActiveTurn(detail.thread.id, detail.active_turn.id, 0);
        }
      } catch (error) {
        if (mountedRef.current) setLoadError(error);
      } finally {
        if (mountedRef.current) setLoading(false);
      }
    },
    [agentKey, attachActiveTurn],
  );

  useEffect(() => {
    if (!threadId) return;
    // If this instance just created the thread itself, skip reloading and interrupting its stream.
    if (activeThreadRef.current?.id === threadId) {
      return;
    }
    void loadThread(threadId);
  }, [threadId, loadThread]);

  useEffect(() => {
    if (!initialThread) return;
    setStreamState((prev) => {
      if (!prev.thread || prev.thread.id !== initialThread.id) return prev;
      if (initialThread.version <= prev.thread.version) return prev;
      activeThreadRef.current = initialThread;
      return { ...prev, thread: initialThread };
    });
  }, [initialThread]);

  const scrollToLatest = useCallback(() => {
    const node = messagesRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, []);

  useLayoutEffect(() => {
    if (followLatestRef.current) scrollToLatest();
  }, [streamState.messages.length, streamState.streamingContent, outgoing, scrollToLatest]);

  async function loadEarlier() {
    const targetId = activeThreadIdRef.current;
    if (!targetId || nextBeforeSeq === null || loadingEarlier) return;
    setLoadingEarlier(true);
    try {
      const page = await getRegularChat(agentKey, targetId, {
        before_seq: nextBeforeSeq,
        limit: REGULAR_CHAT_MESSAGE_PAGE_SIZE,
      });
      if (!mountedRef.current) return;
      setStreamState((prev) => ({
        ...prev,
        thread: page.thread,
        messages: mergeRegularChatMessages(page.messages, prev.messages),
      }));
      setHasEarlier(page.has_more);
      setNextBeforeSeq(page.next_before_seq);
    } catch (error) {
      if (mountedRef.current) setSendError(error);
    } finally {
      if (mountedRef.current) setLoadingEarlier(false);
    }
  }

  async function handleSend() {
    const trimmed = draft.trim();
    const hasFiles = attachments.entries.length > 0;
    if ((!trimmed && !hasFiles) || sending || isStreaming) return;
    if (!attachments.ready) {
      setAttachmentError("Wait for your files to upload or remove them before sending.");
      return;
    }

    const attachmentIds = attachments.ids();
    const attachmentSnapshots = attachments.entries.map(({ id, name, size }) => ({
      id,
      name,
      size,
    }));
    const rawDraft = draft;
    const messageId = randomUuid();

    setSending(true);
    setSendError("");
    setAttachmentError("");
    followLatestRef.current = true;
    setAway(false);

    let targetThread = activeThreadRef.current;
    try {
      if (!targetThread) {
        targetThread = await createRegularChat(agentKey);
        if (!mountedRef.current) return;
        activeThreadRef.current = targetThread;
        activeThreadIdRef.current = targetThread.id;
        setStreamState((prev) => ({ ...prev, thread: targetThread }));
        callbacksRef.current.onThreadCreated(targetThread);
      }
    } catch (error) {
      if (mountedRef.current) {
        setSendError(error);
        setSending(false);
      }
      return;
    }

    const nextSeq =
      (streamState.messages[streamState.messages.length - 1]?.seq ?? 0) + 1;
    setOutgoing({
      id: messageId,
      thread_id: targetThread.id,
      agent_key: agentKey,
      seq: nextSeq,
      role: "user",
      content: rawDraft,
      created_at: new Date().toISOString(),
      attachment_ids: attachmentIds,
      attachments: [],
      sources: [],
      external_id: null,
    });
    setDraft("");
    if (attachmentIds.length > 0) {
      attachments.removeMany(attachmentIds);
    }

    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;

    let savedOnServer = false;
    let sawTerminal = false;
    let currentTurnId: string | null = null;
    let lastEventId = 0;

    setStreamState((prev) => ({
      ...prev,
      turnStatus: "queued",
      streamingContent: "",
      streamingSources: [],
      turnError: null,
      turnErrorCode: null,
    }));

    try {
      await streamRegularChatMessage(
        agentKey,
        targetThread.id,
        {
          message_id: messageId,
          content: rawDraft,
          attachment_ids: attachmentIds,
          expected_version: targetThread.version,
          auto_title: true,
        },
        {
          signal: controller.signal,
          onEvent: (event) => {
            lastEventId = Math.max(lastEventId, event.id || 0);
            if (event.event === "message_saved") {
              savedOnServer = true;
              currentTurnId = event.data.turn_id;
            } else if (event.event === "turn_started" || event.event === "delta") {
              currentTurnId = event.data.turn_id;
            } else if (
              event.event === "turn_completed" ||
              event.event === "turn_failed" ||
              event.event === "turn_cancelled"
            ) {
              sawTerminal = true;
            }
            handleStreamEvent(event);
          },
        },
      );
      if (
        !sawTerminal &&
        !controller.signal.aborted &&
        mountedRef.current &&
        currentTurnId
      ) {
        await attachActiveTurn(targetThread.id, currentTurnId, lastEventId);
      }
    } catch (error) {
      if ((error as Error)?.name === "AbortError") {
        // User stopped or navigated away.
      } else if (mountedRef.current) {
        setSendError(error);
        setOutgoing(null);
        if (!savedOnServer) {
          setDraft(rawDraft);
          if (attachmentSnapshots.length > 0) {
            try {
              attachments.restore(attachmentSnapshots);
            } catch {
              // Ignore restore cap errors.
            }
          }
          setStreamState((prev) => ({
            ...prev,
            activeTurnId: null,
            turnStatus: "idle",
            streamingContent: "",
            streamingSources: [],
          }));
        } else if (currentTurnId) {
          void attachActiveTurn(targetThread.id, currentTurnId, lastEventId);
        }
      }
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      if (mountedRef.current) {
        setSending(false);
      }
    }
  }

  async function handleStop() {
    const targetId = activeThreadIdRef.current;
    const turnId = streamState.activeTurnId;
    if (stopping) return;
    setStopping(true);
    try {
      if (targetId && turnId) {
        await cancelRegularChatTurn(agentKey, targetId, turnId);
      }
      streamAbortRef.current?.abort();
      streamAbortRef.current = null;
      if (mountedRef.current) {
        setStreamState((prev) => ({
          ...prev,
          activeTurnId: null,
          turnStatus: "cancelled",
          streamingContent: "",
          streamingSources: [],
        }));
      }
    } catch (error) {
      if (mountedRef.current) setSendError(error);
    } finally {
      if (mountedRef.current) setStopping(false);
    }
  }

  function startRename() {
    if (!streamState.thread) return;
    setRenameDraft(streamState.thread.title);
    setRenameError("");
    setRenaming(true);
  }

  async function submitRename(event: React.FormEvent) {
    event.preventDefault();
    const current = streamState.thread;
    const trimmed = renameDraft.trim();
    if (!current || !trimmed || renameSaving) return;
    if (trimmed === current.title) {
      setRenaming(false);
      return;
    }
    setRenameSaving(true);
    setRenameError("");
    try {
      const updated = await renameRegularChat(agentKey, current.id, trimmed, current.version);
      if (!mountedRef.current) return;
      activeThreadRef.current = updated;
      setStreamState((prev) => ({ ...prev, thread: updated }));
      callbacksRef.current.onThreadUpdated(updated);
      setRenaming(false);
    } catch (error) {
      if (mountedRef.current) setRenameError(error);
    } finally {
      if (mountedRef.current) setRenameSaving(false);
    }
  }

  async function confirmDeleteThread() {
    const current = streamState.thread;
    if (!current) return;
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    await deleteRegularChat(agentKey, current.id, current.version);
    callbacksRef.current.onThreadDeleted(current.id);
  }

  const activeThread = streamState.thread;
  const title = activeThread?.title || REGULAR_CHAT_DEFAULT_TITLE;
  const sourceLabel = formatThreadSourceLabel(activeThread?.external_source);
  const isStreaming =
    streamState.turnStatus === "queued" || streamState.turnStatus === "running";
  const readiness = regularChatReadinessStatus(status);
  const storageReady = !status || status.tsuchi.state === "ready";
  const chatReady = !status || (storageReady && status.hikari.state === "ready");
  const visibleMessages = outgoing
    ? streamState.messages.some((m) => m.id === outgoing.id)
      ? streamState.messages
      : [...streamState.messages, outgoing]
    : streamState.messages;
  const isEmpty = visibleMessages.length === 0 && !streamState.streamingContent && !isStreaming;
  const canSend =
    chatReady &&
    !loading &&
    !sending &&
    !isStreaming &&
    attachments.ready &&
    (draft.trim().length > 0 || attachments.entries.length > 0);

  const turnStatusLine = readiness ? (
    <ChatStatusLine status={readiness} onFix={onOpenSettings} />
  ) : streamState.turnStatus === "queued" ? (
    <p className="composer-status" role="status">
      Waiting for reply…
    </p>
  ) : streamState.turnStatus === "running" && !streamState.streamingContent ? (
    <p className="composer-status" role="status">
      Writing reply…
    </p>
  ) : null;

  return (
    <section className="chat regular-chat" aria-label={`Chat: ${title}`}>
      <header className="screen-head regular-chat-head">
        {renaming && activeThread ? (
          <form className="regular-chat-rename-form" onSubmit={(e) => void submitRename(e)}>
            <input
              type="text"
              className="regular-chat-rename-input"
              aria-label="Chat title"
              value={renameDraft}
              maxLength={120}
              autoFocus
              disabled={renameSaving}
              onChange={(e) => setRenameDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  e.preventDefault();
                  setRenaming(false);
                  setRenameError("");
                }
              }}
            />
            <button
              type="submit"
              className="icon"
              aria-label="Save title"
              title="Save title"
              disabled={renameSaving || !renameDraft.trim()}
            >
              <Check size={16} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="icon"
              aria-label="Cancel rename"
              title="Cancel rename"
              disabled={renameSaving}
              onClick={() => {
                setRenaming(false);
                setRenameError("");
              }}
            >
              <X size={16} aria-hidden="true" />
            </button>
          </form>
        ) : (
          <div className="regular-chat-title-group">
            <h1 className="screen-title regular-chat-title" title={title}>
              {title}
            </h1>
            {sourceLabel && (
              <span className="regular-chat-source-pill">Imported from {sourceLabel}</span>
            )}
          </div>
        )}
        <div className="screen-actions regular-chat-actions">
          <button
            type="button"
            className="icon"
            aria-label="New chat"
            title="New chat"
            onClick={onNewChat}
          >
            <Plus size={16} aria-hidden="true" />
          </button>
          {activeThread && !renaming && (
            <>
              <button
                type="button"
                className="icon"
                aria-label="Rename chat"
                title="Rename chat"
                onClick={startRename}
              >
                <Pencil size={15} aria-hidden="true" />
              </button>
              <ActionMenu
                label="Chat options"
                items={[
                  {
                    label: "Rename",
                    icon: <Pencil size={14} aria-hidden="true" />,
                    onSelect: startRename,
                  },
                  {
                    label: "Delete",
                    icon: <Trash2 size={14} aria-hidden="true" />,
                    danger: true,
                    onSelect: () => setConfirmDelete(true),
                  },
                ]}
              />
            </>
          )}
        </div>
      </header>

      <ProblemMessage error={renameError} onDismiss={() => setRenameError("")} />

      <div className="messages-stage">
        {loading && visibleMessages.length === 0 ? (
          <Loading fill>Loading chat…</Loading>
        ) : loadError && visibleMessages.length === 0 ? (
          <div className="center-stage">
            <ProblemMessage
              error={loadError}
              about={{ item: "chat" }}
              onRetry={threadId ? () => void loadThread(threadId) : undefined}
            />
          </div>
        ) : (
          <div
            className="messages"
            ref={messagesRef}
            role="region"
            aria-label="Chat messages"
            tabIndex={-1}
            onScroll={(event) => {
              const node = event.currentTarget;
              const near = node.scrollHeight - node.clientHeight - node.scrollTop <= NEAR_LATEST;
              followLatestRef.current = near;
              setAway(!near);
            }}
          >
            <div className={`messages-inner regular-chat-messages ${isEmpty ? "is-empty" : ""}`}>
              {isEmpty ? (
                <div className="regular-chat-empty">
                  <h2>What can I help with?</h2>
                  <p className="regular-chat-empty-hint">
                    Ask a question, draft text, analyze files, or explore a topic in its own chat.
                  </p>
                  <ul className="chat-starters" aria-label="Example prompts">
                    {REGULAR_CHAT_STARTERS.map((starter) => (
                      <li key={starter}>
                        <button
                          type="button"
                          disabled={!chatReady}
                          onClick={() => {
                            setDraft(starter);
                            composerRef.current?.focus();
                          }}
                        >
                          {starter}
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : (
                hasEarlier && (
                  <button
                    type="button"
                    className="earlier"
                    disabled={loadingEarlier}
                    onClick={() => void loadEarlier()}
                  >
                    {loadingEarlier ? "Loading earlier messages…" : "Show earlier messages"}
                  </button>
                )
              )}

              {visibleMessages.map((message, index) => {
                const previous = visibleMessages[index - 1];
                const next = visibleMessages[index + 1];
                const gap = (a?: RegularChatMessage, b?: RegularChatMessage) =>
                  !a ||
                  !b ||
                  new Date(b.created_at).getTime() - new Date(a.created_at).getTime() > BREAK_MS;
                const split = gap(previous, message);
                const first = split || previous?.role !== message.role;
                const last = gap(message, next) || next?.role !== message.role;
                return (
                  <Fragment key={message.id}>
                    {split && (
                      <div className="time-break" role="separator">
                        <time dateTime={message.created_at}>{breakLabel(message.created_at)}</time>
                      </div>
                    )}
                    <article
                      className={`message regular-chat-message ${message.role} ${first ? "first" : ""} ${last ? "last" : ""} ${message === outgoing ? "sending" : ""}`}
                      title={stamp(message.created_at)}
                    >
                      <h3 className="sr-only">
                        {message.role === "user" ? "You" : "Assistant"}
                      </h3>
                      {message.content && (
                        <div className="body">
                          <Markdown>{message.content}</Markdown>
                        </div>
                      )}
                      {message.attachments.length > 0 && (
                        <div className="regular-chat-attachments">
                          {message.attachments.map((attachment) => (
                            <MessageAttachmentView key={attachment.id} attachment={attachment} />
                          ))}
                        </div>
                      )}
                      <SourcesFooter sources={message.sources} />
                    </article>
                  </Fragment>
                );
              })}

              {streamState.streamingContent ? (
                <article
                  className="message regular-chat-message assistant first last streaming"
                  aria-live="polite"
                >
                  <h3 className="sr-only">Assistant</h3>
                  <div className="body">
                    <Markdown>{streamState.streamingContent}</Markdown>
                  </div>
                  <SourcesFooter sources={streamState.streamingSources} />
                </article>
              ) : (
                isStreaming && (
                  <div className="typing" role="status" aria-label="Assistant is replying">
                    <i />
                    <i />
                    <i />
                  </div>
                )
              )}
            </div>
          </div>
        )}

        {away && (
          <button
            type="button"
            className="jump-latest"
            onClick={() => {
              followLatestRef.current = true;
              setAway(false);
              scrollToLatest();
              messagesRef.current?.focus({ preventScroll: true });
            }}
          >
            <ArrowDown size={14} aria-hidden="true" />
            Jump to latest
          </button>
        )}
      </div>

      <ChatComposer
        id="regular-chat-message"
        label="Message"
        placeholder={chatReady ? "Ask anything…" : "Set up an AI model to start chatting"}
        value={draft}
        onChange={setDraft}
        onSubmit={() => void handleSend()}
        canSend={canSend}
        sendLabel="Send"
        sending={sending || isStreaming}
        disabled={loading || !storageReady}
        autoFocus
        inputRef={composerRef}
        onStop={isStreaming ? () => void handleStop() : undefined}
        stopping={stopping}
        stopHint="Stops the reply being written in this chat."
        attach={{
          label: "Attach files",
          title: ATTACH_TITLE,
          disabled: loading || !storageReady || isStreaming,
          onFiles: (files) => {
            try {
              attachments.add(files);
              setAttachmentError("");
            } catch (error) {
              setAttachmentError(error);
            }
          },
        }}
        voice={chatReady && !isStreaming}
        problem={
          <>
            <ProblemMessage
              error={sendError || streamState.turnError}
              about={{ item: "chat" }}
              onDismiss={() => {
                setSendError("");
                setStreamState((prev) => ({
                  ...prev,
                  turnError: null,
                  turnErrorCode: null,
                }));
              }}
            />
            <ProblemMessage
              error={attachmentError}
              onDismiss={() => setAttachmentError("")}
            />
          </>
        }
        notices={
          streamState.turnStatus === "cancelled" ? (
            <Notice
              onDismiss={() =>
                setStreamState((prev) => ({ ...prev, turnStatus: "idle" }))
              }
            >
              Reply stopped.
            </Notice>
          ) : null
        }
        status={turnStatusLine}
        context={<AttachmentPicker attachments={attachments} disabled={loading || isStreaming} />}
      />

      {confirmDelete && activeThread && (
        <ConfirmDialog
          title={`Delete "${activeThread.title}"?`}
          message="This chat and all of its messages will be permanently deleted. This can't be undone."
          confirm="Delete"
          tone="danger"
          onConfirm={confirmDeleteThread}
          onClose={() => setConfirmDelete(false)}
        />
      )}
    </section>
  );
}
