import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { ArrowUp, ArrowDown, ArrowUpRight } from "lucide-react";
import Markdown from "./Markdown";
import Composer, { readiness } from "./Composer";
import Pet, { useMood } from "./Pet.tsx";
import AgentCard from "./AgentCard";
import type { AgentSettingsView } from "./agentSettings";
import type { SettingsSectionId } from "./settings/sections";
import ChatMenu from "./ChatMenu";
import ChatWelcome from "./ChatWelcome";
import { activeLabel } from "./presence";
import { useAgentPet } from "./PetContext";
import { agentPath, api, resolveKadanApiUrl } from "./api";
import { isRetryable, retryable } from "./problem";
import type { PetState } from "./pet";
import type { AgentRun, Asset, DreamStage, ImageJob, Message, PetExpressionState, PluginJob, Resource, RunSnapshot, SleepPhase, Status } from "./types";
import { activeRun, cancellableImage, cancellablePluginJob, currentResponseOutcome, imageStatus, isImageAsset, latestConversation, messageReceipt, pluginJobStatus, readinessStatus, REPLY_STOPPED, replyStatus, sleepStatus, visibleImageJobs, visiblePluginJobs } from "./agentRuns";
import { sleepPresenceLabel, wakeAgentEarly, wakeReactionForTransition } from "./dreaming";
import ChatStatusLine from "./ChatStatusLine";
import { randomUuid } from "./uuid";
import { ChatAttachments } from "./attachments";
import { chatStorageKeys, confirmSend, copyPendingToDraft, discardUnassignedPending, queueSend, readPending, type PendingMessage } from "./outbox";
import { resolveChatPetRestingMood } from "./routines";
import SaveChatResult from "./SaveChatResult";
import ProblemMessage from "./ProblemMessage";
import { StatusPill } from "./ui";
import { useUndoDiscard, type UnsentMessage } from "./ChatComposer";
import { CLOSE_SEARCH, CLOSE_SEARCH_AND_JUMP, JUMP_TO_LATEST, matchLabel, NEXT_MATCH, PREVIOUS_MATCH, SEARCH_LABEL, searchCount } from "./chatActions";

interface Props {
  agentKey: string;
  agentName: string;
  chain: Resource;
  status: Status | null;
  entrance: PetState;
  onChange: (value: Resource) => void;
  onBusy: (value: boolean) => void;
  /** Opens the pet editor from the agent card. Required so the card always offers it. */
  onEditPet: () => void;
  /** Opens one Settings section; `view` opens one part of Your agent, such as memories. */
  onOpenSettings: (section: SettingsSectionId, view?: AgentSettingsView) => void;
  onAgentName?: (name: string) => void;
  heartbeatPulsing?: boolean;
  onHeartbeatPulsing?: (pulsing: boolean) => void;
  onUnreadFailedRoutineRuns?: (count: number) => void;
  blocked: boolean;
  refreshStatus: () => Promise<void>;
  /** True when the desktop right-hand Companion Rail is showing the active pet. */
  companionRailOpen?: boolean;
  /** Opens Space, where saved replies live. */
  onOpenSpace?: (itemId?: string) => void;
}
/** Messages further apart than 30 minutes get a full-width timestamp divider bar. */
const BREAK_MS = 30 * 60 * 1000;
/** Older messages render on request so a long chain opens quickly. */
const PAGE = 200;
const NEAR_LATEST = 80;
const ACTIVE_POLL_MS = 350;
const IDLE_POLL_MS = 2000;
const ROLE = { user: "You", system: "Kadan", tool: "Tool" } as const;

function breakLabel(value: string) {
  const date = new Date(value);
  const now = new Date();
  const time = date
    .toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", hour12: true })
    .toLowerCase();
  const days = Math.round(
    (new Date(now).setHours(0, 0, 0, 0) - new Date(date).setHours(0, 0, 0, 0)) / 86400000,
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
const stamp = (value: string) =>
  new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

function Attachment({ agentKey, id }: { agentKey: string; id: string }) {
  const [asset, setAsset] = useState<Asset | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const path = `${agentPath(agentKey)}/assets/${encodeURIComponent(id)}`;
  useEffect(() => {
    let closed = false;
    setAsset(null);
    setFailed(false);
    api<Asset>(path).then((value) => {
      if (!closed) setAsset(value);
    }).catch(() => { if (!closed) setFailed(true); });
    return () => { closed = true; };
  }, [path, attempt]);
  if (failed) return <span className="attachment-link">Can't load this file.
    <button type="button" className="text-link" onClick={() => setAttempt(attempt + 1)}>Try again</button></span>;
  if (!asset) return <span className="attachment-link">Loading file…</span>;
  const content = resolveKadanApiUrl(`${path}/content`);
  return isImageAsset(asset) ? (
    <a className="message-image" href={content} target="_blank" rel="noreferrer">
      <img src={content} alt={asset.title || asset.filename} loading="lazy" onError={() => setFailed(true)} />
    </a>
  ) : <a className="attachment-link" href={`${content}?download=true`}>{asset.title || asset.filename}<ArrowUpRight size={12} /></a>;
}

export default function Chat({
  agentKey,
  agentName,
  chain,
  status,
  entrance,
  onChange,
  onBusy,
  onEditPet,
  onAgentName,
  heartbeatPulsing,
  onHeartbeatPulsing,
  onUnreadFailedRoutineRuns,
  blocked,
  refreshStatus,
  companionRailOpen = false,
  onOpenSettings,
  onOpenSpace,
}: Props) {
  const petSheet = useAgentPet(agentKey);
  const { draft: draftKey, pending: pendingKey } = chatStorageKeys(agentKey, chain.id);
  const pending = useRef<PendingMessage | null>(
    confirmSend(readPending(sessionStorage.getItem(pendingKey)), chain.messages),
  );
  const [recovery, setRecovery] = useState(pending.current);
  const [unassigned, setUnassigned] = useState(() => readPending(sessionStorage.getItem(`${draftKey}.pending`)));
  const [draft, setDraft] = useState(() => sessionStorage.getItem(draftKey) || "");
  const [, redrawAttachments] = useState(0);
  const [attachments] = useState(() => new ChatAttachments(agentKey, chain.id, sessionStorage,
    () => redrawAttachments(value => value + 1)));
  useEffect(() => {
    attachments.start();
    return () => attachments.stop();
  }, [attachments]);
  const [sending, setSending] = useState(false);
  const [runs, setRuns] = useState<AgentRun[]>([]);
  const [images, setImages] = useState<ImageJob[]>([]);
  const [pollError, setPollError] = useState<unknown>("");
  const [stopping, setStopping] = useState(false);
  const generating = runs.some(activeRun);
  /** The message being sent, shown before Tsuchi confirms it. */
  const [outgoing, setOutgoing] = useState<Message | null>(null);
  const [pluginJobs, setPluginJobs] = useState<PluginJob[]>([]);
  const imagePending =
    images.some((job) => cancellableImage(job) || job.status === "cancelling" || (job.status === "completed" && !job.delivered_message_id)) ||
    pluginJobs.some((job) => cancellablePluginJob(job) || job.status === "cancelling" || (job.status === "completed" && !job.delivered_message_id));
  const [runsLoadedScope, setRunsLoadedScope] = useState<string | null>(null);
  const [error, setError] = useState<unknown>("");
  const [shown, setShown] = useState(PAGE);
  const scope = `${agentKey}:${chain.id}`;
  const closedFind = { scope, open: false, query: "", messageId: "" };
  const [findState, setFind] = useState(closedFind);
  const find = findState.scope === scope ? findState : closedFind;
  const findButton = useRef<HTMLButtonElement>(null);
  const messageElements = useRef(new Map<string, HTMLElement>());
  const messages = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);
  const jumpRequested = useRef(false);
  const [away, setAway] = useState(false);
  const [card, setCard] = useState(false);
  const closeCard = useCallback(() => setCard(false), []);
  // Tool activity saved by the retired plugin system is history the model no longer sees.
  const saved = chain.messages.filter((message) => message.role !== "tool");
  const currentChain = useRef(chain);
  currentChain.current = latestConversation(currentChain.current, chain);
  const mutation = useRef(0);
  const sendLock = useRef(false);
  const callbacks = useRef({
    onChange,
    refreshStatus,
    onAgentName,
    onHeartbeatPulsing,
    onUnreadFailedRoutineRuns,
  });
  callbacks.current = {
    onChange,
    refreshStatus,
    onAgentName,
    onHeartbeatPulsing,
    onUnreadFailedRoutineRuns,
  };
  const ready = readiness(status);
  const [dictating, setDictating] = useState(false);
  const [snapshotHeartbeatPulsing, setSnapshotHeartbeatPulsing] = useState<boolean | null>(null);
  const [sleepPhase, setSleepPhase] = useState<SleepPhase>("awake");
  const [wakeAtLocal, setWakeAtLocal] = useState<string | null>(null);
  const [dreamingStage, setDreamingStage] = useState<DreamStage | null>(null);
  const [wakingEarly, setWakingEarly] = useState(false);
  const previousSleepPhase = useRef<SleepPhase>("awake");
  const earlyWakeRequested = useRef(false);
  // Hikari loads the model on demand; the first reply waits for it without a deadline.
  const modelLoading = generating && status?.hikari.state === "ready" && status.hikari.model_state === "loading";
  const progress = replyStatus(agentName, runs, status?.hikari, sleepPhase);
  const sleepingStatus = sleepStatus(agentName, sleepPhase, wakeAtLocal);
  const typing = runs.some((run) => run.status === "running") && !modelLoading;
  const conversationRuns = runs.filter((run) => run.conversation_id === chain.id);
  const streamingRun = [...conversationRuns]
    .reverse()
    .find((run) => run.status === "running" && run.draft?.trim());
  const streamingDraft = streamingRun?.draft ?? "";
  const activePolling = useRef(false);
  activePolling.current = generating || sending || imagePending;
  const [expression, setExpression] = useState<PetExpressionState | null>(null);
  const effectiveHeartbeatPulsing =
    snapshotHeartbeatPulsing !== null ? snapshotHeartbeatPulsing : Boolean(heartbeatPulsing);
  const [mood, react, restingMood] = useMood(
    resolveChatPetRestingMood({
      statusLoaded: Boolean(status),
      modelLoading,
      typing,
      generating: sleepPhase === "sleeping" ? typing : generating,
      imagePending,
      chatReady: ready.chat,
      hasDraft: Boolean(draft.trim()),
      heartbeatPulsing: false,
    }),
    {
      expression,
      conversationId: chain.id,
      heartbeatPulsing: effectiveHeartbeatPulsing,
      activeRun: generating,
      sleepPhase,
      dreamingStage,
    },
    petSheet,
  );
  const reactRef = useRef(react);
  reactRef.current = react;
  const items = outgoing ? [...saved, outgoing] : saved;
  const previousItems = useRef({ scope, count: items.length });
  const discardedMessage = useUndoDiscard<{ earlier: boolean; message: PendingMessage }>(({ earlier, message }) => {
    if (earlier) {
      sessionStorage.setItem(`${draftKey}.pending`, JSON.stringify(message));
      setUnassigned(message);
    } else if (!pending.current) {
      savePending(message);
    }
  });
  const query = find.open ? find.query.trim().toLowerCase() : "";
  const addedItems = previousItems.current.scope === scope ? Math.max(0, items.length - previousItems.current.count) : 0;
  const shownCount = shown + ((!followLatest.current || query) ? addedItems : 0);
  const matches = query ? saved.filter((message) => message.content.toLowerCase().includes(query)) : [];
  const match = matches.find((message) => message.id === find.messageId) ?? matches[0];
  const matchIndex = match ? matches.indexOf(match) : -1;
  const matchShown = match ? items.length - items.findIndex((message) => message.id === match.id) : 0;
  const visible = items.slice(-shownCount);
  const hidden = items.length - visible.length;
  let lastUser = visible.length - 1;
  while (lastUser >= 0 && visible[lastUser].role !== "user") lastUser--;
  const receipt = messageReceipt(
    chain.id,
    visible,
    lastUser,
    outgoing,
    runs,
    status?.hikari,
    runsLoadedScope === scope,
  );

  useLayoutEffect(() => {
    followLatest.current = true;
    setAway(false);
    setFind({ scope, open: false, query: "", messageId: "" });
    setShown(PAGE);
    previousItems.current = { scope, count: items.length };
    scrollToLatest();
  }, [scope]);
  useEffect(() => {
    const observer = new ResizeObserver(() => {
      if (followLatest.current && !query) scrollToLatest();
    });
    if (messages.current) observer.observe(messages.current);
    return () => observer.disconnect();
  }, [scope, query]);
  useLayoutEffect(() => {
    const added = items.length - previousItems.current.count;
    if (previousItems.current.scope === scope && added > 0 && (!followLatest.current || query)) {
      // Keep the message being read inside the presentation window as replies arrive.
      setShown((count) => count + added);
    }
    previousItems.current = { scope, count: items.length };
    if (!query && followLatest.current) scrollToLatest();
  }, [scope, items.length, typing, streamingDraft]);
  useLayoutEffect(() => {
    if (matchShown > shownCount) setShown((count) => Math.max(count, matchShown));
  }, [matchShown, shownCount]);
  const matchVisible = matchShown > 0 && matchShown <= shownCount;
  useLayoutEffect(() => {
    if (match && matchVisible) {
      followLatest.current = false;
      setAway(true);
      messageElements.current.get(match.id)?.scrollIntoView({ block: "center" });
    }
  }, [match?.id, query, matchVisible]);
  useLayoutEffect(() => {
    if (!jumpRequested.current) return;
    jumpRequested.current = false;
    scrollToLatest();
    messages.current?.focus({ preventScroll: true });
  });
  useEffect(() => {
    if (match && match.id !== find.messageId) setFind({ ...find, messageId: match.id });
  }, [match?.id, find.messageId]);
  useEffect(() => react(entrance, 2), [entrance, react]);
  useEffect(() => {
    let closed = false;
    let timer: ReturnType<typeof setTimeout>;
    let completedRuns: Set<string> | undefined;
    let followUp: ReturnType<typeof setTimeout> | undefined;
    let pollVersion = 0;
    async function poll() {
      const revision = mutation.current;
      let active = activePolling.current;
      try {
        const snapshot = await api<RunSnapshot>(`${agentPath(agentKey)}/conversations/${chain.id}/runs`);
        if (!closed && revision === mutation.current) {
          accept(snapshot.conversation);
          if (snapshot.agent_name?.trim()) callbacks.current.onAgentName?.(snapshot.agent_name);
          setRuns(snapshot.runs);
          setExpression(snapshot.pet_expression ?? null);
          const version = ++pollVersion;
          const completed = snapshot.runs.filter(run => run.status === "completed" && run.delivered_message_ids?.length);
          if (completedRuns && completed.some(run => !completedRuns?.has(run.id))) {
            clearTimeout(followUp);
            followUp = setTimeout(() => {
              void api<PetExpressionState | null>(`${agentPath(agentKey)}/pet-expression`).then(value => {
                if (!closed && revision === mutation.current && version === pollVersion) setExpression(value);
              }).catch(() => { /* The next run snapshot will refresh the pet. */ });
            }, 500);
          }
          completedRuns = new Set(completed.map(run => run.id));
          setRunsLoadedScope(scope);
          setImages(snapshot.images);
          const nextPluginJobs = snapshot.plugin_jobs ?? [];
          setPluginJobs(nextPluginJobs);
          if (typeof snapshot.heartbeat_pulsing === "boolean") {
            setSnapshotHeartbeatPulsing(snapshot.heartbeat_pulsing);
            callbacks.current.onHeartbeatPulsing?.(snapshot.heartbeat_pulsing);
          }
          if (typeof snapshot.unread_failed_routine_runs === "number") {
            callbacks.current.onUnreadFailedRoutineRuns?.(snapshot.unread_failed_routine_runs);
          }
          const nextPhase: SleepPhase = snapshot.sleep_phase ?? "awake";
          const wakeReaction = wakeReactionForTransition(
            previousSleepPhase.current,
            nextPhase,
            earlyWakeRequested.current,
          );
          if (wakeReaction) {
            reactRef.current(wakeReaction, 1);
            earlyWakeRequested.current = false;
          }
          previousSleepPhase.current = nextPhase;
          setSleepPhase(nextPhase);
          setWakeAtLocal(snapshot.wake_at_local ?? null);
          setDreamingStage(snapshot.dreaming_stage ?? null);
          setPollError("");
          active =
            sendLock.current ||
            snapshot.runs.some(activeRun) ||
            snapshot.images.some(
              (job) => cancellableImage(job) || job.status === "cancelling" || (job.status === "completed" && !job.delivered_message_id),
            ) ||
            nextPluginJobs.some(
              (job) => cancellablePluginJob(job) || job.status === "cancelling" || (job.status === "completed" && !job.delivered_message_id),
            );
          activePolling.current = active;
        }
      } catch (e) {
        if (!closed) setPollError(e);
      } finally {
        if (!closed && (typeof document === "undefined" || document.visibilityState !== "hidden")) {
          timer = setTimeout(poll, active ? ACTIVE_POLL_MS : IDLE_POLL_MS);
        }
      }
    }
    const onVis = () => {
      if (closed) return;
      if (document.visibilityState === "hidden") {
        clearTimeout(timer);
      } else {
        clearTimeout(timer);
        void poll();
      }
    };
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVis);
    }
    void poll();
    // Closing the view only stops polling; the agent and image jobs continue on the server.
    return () => {
      closed = true;
      clearTimeout(timer);
      clearTimeout(followUp);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVis);
      }
    };
  }, [agentKey, chain.id]);
  useEffect(() => {
    if (!generating) return;
    const timer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      void callbacks.current.refreshStatus();
    }, 2000);
    void callbacks.current.refreshStatus();
    return () => clearInterval(timer);
  }, [generating]);
  useEffect(() => {
    try {
      if (draft) sessionStorage.setItem(draftKey, draft);
      else sessionStorage.removeItem(draftKey);
    } catch {
      // Ignore storage error.
    }
  }, [draft, draftKey]);
  useEffect(() => {
    syncPending(chain.messages);
  }, [chain.messages]);

  function syncPending(messages: Resource["messages"]) {
    const stored = readPending(sessionStorage.getItem(pendingKey));
    const confirmed = confirmSend(stored, messages);
    savePending(confirmed);
  }
  function savePending(value: PendingMessage | null) {
    pending.current = value;
    setRecovery(value);
    if (value) sessionStorage.setItem(pendingKey, JSON.stringify(value));
    else sessionStorage.removeItem(pendingKey);
  }
  function accept(value: Resource) {
    const latest = latestConversation(currentChain.current, value);
    syncPending(latest.messages);
    if (!pending.current) setOutgoing(null);
    if (latest !== currentChain.current) {
      currentChain.current = latest;
      callbacks.current.onChange(latest);
    }
  }
  async function send(generate: boolean, retry?: PendingMessage) {
    const text = retry?.content ?? draft;
    if (!text.trim() || sendLock.current || sending || blocked) return;
    if (!retry && !attachments.ready) {
      setError("Wait for your files to upload or remove them before sending.");
      return;
    }
    syncPending(currentChain.current.messages);
    if (pending.current && (!retry || retry.id !== pending.current.id)) {
      setError("Try again, edit, or discard your unsent message first.");
      return;
    }
    const message = queueSend(pending.current, retry ?? {
      id: randomUuid(), content: text, generate, attachment_ids: attachments.ids(),
      ...(attachments.entries.length > 0 && {
        attachments: attachments.entries.map(({ id, name, size }) => ({ id, name, size })),
      }),
    });
    discardedMessage.clear();
    const messageId = message.id;
    if (!query) {
      followLatest.current = true;
      setAway(false);
    }
    savePending(message);
    sendLock.current = true;
    mutation.current++;
    setSending(true);
    onBusy(true);
    setError("");
    setOutgoing({
      id: messageId,
      role: "user",
      content: text,
      created_at: new Date().toISOString(),
      resource_ids: [],
      attachment_ids: message.attachment_ids ?? [],
      sources: [],
    });
    if (!retry) {
      setDraft("");
      attachments.removeMany(message.attachment_ids ?? []);
    }
    const path = `${agentPath(agentKey)}/conversations/${chain.id}`;
    try {
      if (!generate) {
        accept(
          await api<Resource>(`${path}/notes`, {
            content: text,
            expected_version: currentChain.current.version,
            message_id: messageId,
            attachment_ids: message.attachment_ids ?? [],
          }),
        );
        react("waving");
      } else {
        const result = await api<{ run: AgentRun; conversation: Resource }>(`${path}/runs`, {
          content: text,
          expected_version: currentChain.current.version,
          message_id: messageId,
          attachment_ids: message.attachment_ids ?? [],
        });
        accept(result.conversation);
        setRuns((previous) => [...previous.filter((run) => run.id !== result.run.id), result.run]);
      }
    } catch (e) {
      react("failed", 2);
      setError(e);
      try {
        accept(await api<Resource>(`${agentPath(agentKey)}/resources/${chain.id}`));
      } catch {
        /* Keep the already confirmed messages visible. */
      }
      if (pending.current?.id === messageId) setOutgoing(null);
      void refreshStatus();
    } finally {
      setSending(false);
      onBusy(false);
      sendLock.current = false;
      mutation.current++;
    }
  }
  function unsentMessage(): UnsentMessage | null {
    if (recovery) {
      if (sending) return null;
      return {
        content: recovery.content,
        details: recovery.attachment_ids?.map(id => <Attachment key={id} agentKey={agentKey} id={id} />),
        retryDisabled: !ready.storage || (recovery.generate && !ready.chat),
        disabled: blocked,
        onRetry: () => void send(recovery.generate, recovery),
        onEdit: () => {
          try {
            setDraft(copyPendingToDraft(draft, recovery));
            if (recovery.attachments) attachments.restore(recovery.attachments);
            savePending(null);
          } catch (error) { setError(error); }
        },
        onDiscard: () => {
          savePending(null);
          discardedMessage.discard({ earlier: false, message: recovery });
        },
      };
    }
    if (!unassigned) return null;
    // Its chat was never saved, so Try again sends the text here as a new message.
    const forget = () => {
      discardUnassignedPending(sessionStorage, agentKey);
      setUnassigned(null);
    };
    return {
      content: unassigned.content,
      retryDisabled: sending || dictating || !ready.storage || (unassigned.generate && !ready.chat),
      disabled: blocked,
      onRetry: () => {
        forget();
        void send(unassigned.generate, { id: randomUuid(), content: unassigned.content, generate: unassigned.generate });
      },
      onEdit: () => {
        try {
          setDraft(copyPendingToDraft(draft, unassigned));
          forget();
        } catch (error) { setError(error); }
      },
      onDiscard: () => {
        forget();
        discardedMessage.discard({ earlier: true, message: unassigned });
      },
    };
  }
  function reload() {
    setSending(true);
    onBusy(true);
    api<Resource>(`${agentPath(agentKey)}/resources/${chain.id}`)
      .then((value) => {
        accept(value);
        setError("");
      })
      .catch((e) => setError(e))
      .finally(() => {
        setSending(false);
        onBusy(false);
      });
  }
  async function cancelRun() {
    if (stopping) return;
    setStopping(true);
    mutation.current++;
    try {
      for (const run of runs.filter(activeRun)) {
        const updated = await api<AgentRun>(`${agentPath(agentKey)}/runs/${run.id}/cancel`, {});
        setRuns((previous) => previous.map((item) => item.id === updated.id ? updated : item));
      }
    } catch (e) { setError(retryable(e, () => void cancelRun())); }
    finally { setStopping(false); mutation.current++; }
  }
  async function cancelImage(job: ImageJob) {
    if (stopping) return;
    setStopping(true);
    mutation.current++;
    try {
      const updated = await api<ImageJob>(`${agentPath(agentKey)}/image-jobs/${job.id}/cancel`, {});
      setImages((previous) => previous.map((item) => item.id === updated.id ? updated : item));
    } catch (e) { setError(retryable(e, () => void cancelImage(job))); }
    finally { setStopping(false); mutation.current++; }
  }
  async function cancelPluginJob(job: PluginJob) {
    if (stopping) return;
    setStopping(true);
    mutation.current++;
    try {
      const updated = await api<PluginJob>(`${agentPath(agentKey)}/plugin-jobs/${job.id}/cancel`, {});
      setPluginJobs((previous) => previous.map((item) => item.id === updated.id ? updated : item));
    } catch (e) { setError(retryable(e, () => void cancelPluginJob(job))); }
    finally { setStopping(false); mutation.current++; }
  }
  async function handleWakeEarly() {
    if (wakingEarly) return;
    setWakingEarly(true);
    earlyWakeRequested.current = true;
    try {
      const result = await wakeAgentEarly(agentKey);
      const nextPhase = result.status.phase;
      previousSleepPhase.current = nextPhase;
      setSleepPhase(nextPhase);
      setWakeAtLocal(result.status.next_wake_local ?? null);
      setDreamingStage(result.status.active_stage ?? null);
      if (nextPhase === "awake") {
        react("startled", 1);
        earlyWakeRequested.current = false;
      }
      setError("");
    } catch (e) {
      earlyWakeRequested.current = false;
      setError(retryable(e, () => void handleWakeEarly()));
    } finally {
      setWakingEarly(false);
    }
  }
  const outcome = !sending && currentResponseOutcome(chain, conversationRuns);
  const pluginJob = visiblePluginJobs(chain, pluginJobs).at(-1);
  const pluginStatus = pluginJob && pluginJobStatus(pluginJob);
  const imageJob = visibleImageJobs(chain, images).at(-1);
  const pictureStatus = imageJob && imageStatus(imageJob);
  const composerField = useRef<HTMLTextAreaElement>(null);
  function pickStarter(text: string) {
    setDraft(text);
    composerField.current?.focus();
  }
  const statusLine = readinessStatus(agentName, status) ?? progress ?? sleepingStatus ?? pluginStatus ?? pictureStatus ?? (outcome ? REPLY_STOPPED : null);
  const empty = items.length === 0 && !streamingDraft;
  const working = modelLoading || typing || (sleepPhase !== "sleeping" && generating) || imagePending;
  const sleepPresence = sleepPresenceLabel(sleepPhase, wakeAtLocal, dreamingStage);
  const downloadingChat =
    status?.hikari?.state === "model_required" &&
    status.hikari.download_state === "downloading";
  const downloadPct =
    downloadingChat &&
    typeof status?.hikari?.downloaded_bytes === "number" &&
    typeof status?.hikari?.total_bytes === "number" &&
    status.hikari.total_bytes > 0
      ? Math.min(100, Math.round((status.hikari.downloaded_bytes / status.hikari.total_bytes) * 100))
      : null;
  const presenceText = sleepPresence
    ?? (downloadingChat
      ? downloadPct !== null
        ? `Getting ready · ${downloadPct}%`
        : "Getting ready…"
      : working && statusLine
        ? statusLine.text
        : activeLabel(saved));
  const agentCard = card && (
    <AgentCard
      agentName={agentName}
      sheet={petSheet}
      mood={mood}
      presence={presenceText}
      onClose={closeCard}
      onOpenSettings={() => {
        setCard(false);
        onOpenSettings("your-agent");
      }}
      onSeeMemories={() => {
        setCard(false);
        onOpenSettings("your-agent", "memories");
      }}
      onSeeDreamJournal={() => {
        setCard(false);
        onOpenSettings("your-agent", "dream-journal");
      }}
      onEditPet={() => {
        setCard(false);
        onEditPet();
      }}
    />
  );
  function toggleCard(event: React.MouseEvent<HTMLButtonElement>) {
    if (event.detail > 1) {
      if (event.detail === 2 && restingMood === "idle") {
        setCard(false);
        react("happy");
      }
      return;
    }
    if (!card) react("waving");
    setCard(!card);
  }
  function closeFind() {
    setFind(closedFind);
    findButton.current?.focus();
  }
  function scrollToLatest() {
    const element = messages.current;
    if (element) element.scrollTop = element.scrollHeight;
  }
  function moveMatch(direction: number) {
    if (!matches.length) return;
    const index = (matchIndex + direction + matches.length) % matches.length;
    setFind({ ...find, messageId: matches[index].id });
  }
  function jumpToLatest() {
    setFind(closedFind);
    followLatest.current = true;
    setAway(false);
    jumpRequested.current = true;
  }
  const chatMenuEl = (
    <ChatMenu chain={chain} agentName={agentName} buttonRef={findButton}
      searchDisabled={!saved.length && !find.open} onSearch={() => setFind(find.open ? find : { ...closedFind, open: true })} />
  );
  return (
    <section className={`chat ${find.open ? "finding" : ""} ${!empty && !companionRailOpen ? "has-perch" : ""}`} aria-label={`Messages with ${agentName}`}>
      <header className="screen-head chat-head chat-mobile-head">
        <span className="screen-title">
          {(generating || imagePending) && <i aria-hidden="true" />}
          {agentName}
        </span>
        <div className="screen-actions">{chatMenuEl}</div>
      </header>
      <div className="chat-top-actions desktop-only">
        {chatMenuEl}
      </div>
      {find.open && (
        <div className="conversation-find" onKeyDown={(event) => {
          if (event.key === "Escape") { event.preventDefault(); closeFind(); }
        }}>
          <form role="search" aria-label={SEARCH_LABEL} onSubmit={(event) => {
            event.preventDefault();
            moveMatch(1);
          }}>
            <label className="search-field">
              <span className="sr-only">{SEARCH_LABEL}</span>
              <input type="search" autoFocus placeholder={SEARCH_LABEL} value={find.query}
                onChange={(event) => setFind({ ...find, query: event.target.value, messageId: "" })}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && event.shiftKey) { event.preventDefault(); moveMatch(-1); }
                }} />
            </label>
            <span className="find-count" role="status" aria-live="polite">{searchCount(query, matchIndex, matches.length)}</span>
            <button type="button" className="icon" disabled={!matches.length} aria-label={PREVIOUS_MATCH} title={PREVIOUS_MATCH}
              onClick={() => moveMatch(-1)}><ArrowUp size={16} aria-hidden="true" /></button>
            <button type="submit" className="icon" disabled={!matches.length} aria-label={NEXT_MATCH} title={NEXT_MATCH}>
              <ArrowDown size={16} aria-hidden="true" /></button>
            <button type="button" aria-label={CLOSE_SEARCH} onClick={closeFind}>Close</button>
          </form>
        </div>
      )}
      <div className="messages-stage">
      <div className="messages" ref={messages} role="region" aria-label="Chat messages" tabIndex={-1}
        onScroll={(event) => {
          const element = event.currentTarget;
          const near = element.scrollHeight - element.clientHeight - element.scrollTop <= NEAR_LATEST;
          followLatest.current = near;
          setAway(!near);
        }}>
        <div className={`messages-inner ${empty ? "is-empty" : ""}`}>
          {empty ? (
            <div className="home-stage">
              <div className="home-pet">
                <button type="button" className="lookout-pet" aria-label={`Open ${agentName}’s card`}
                  title={agentName} aria-expanded={card} aria-haspopup="dialog" onClick={toggleCard}>
                  <Pet sheet={petSheet} state={mood} size={192} look={mood === "idle"} grounded className="hero-pet" />
                </button>
                {agentCard}
              </div>
              <ChatWelcome name={agentName} onPick={ready.chat && !blocked ? pickStarter : undefined} />
            </div>
          ) : (
            hidden > 0 && (
              <button className="earlier" onClick={() => setShown((count) => count + PAGE)}>
                Show earlier messages
              </button>
            )
          )}
          {visible.map((message, index) => {
            const previous = visible[index - 1];
            const next = visible[index + 1];
            const gap = (a?: Message, b?: Message) =>
              !a || !b || new Date(b.created_at).getTime() - new Date(a.created_at).getTime() > BREAK_MS;
            const split = gap(previous, message);
            const first = split || previous?.role !== message.role;
            const last = gap(message, next) || next?.role !== message.role;
            const sources = message.sources?.length > 0;
            return (
              <Fragment key={message.id}>
                {split && (
                  <div className="time-break" role="separator">
                    <time dateTime={message.created_at}>{breakLabel(message.created_at)}</time>
                  </div>
                )}
                <article
                  ref={(element) => {
                    if (element) messageElements.current.set(message.id, element);
                    else messageElements.current.delete(message.id);
                  }}
                  className={`message ${message.role} ${first ? "first" : ""} ${last ? "last" : ""} ${message === outgoing ? "sending" : ""} ${message.id === match?.id ? "find-match" : ""}`}
                  aria-label={message.id === match?.id ? matchLabel(matchIndex, matches.length) : undefined}
                  title={stamp(message.created_at)}
                >
                  <h3 className={message.role === "user" || message.role === "assistant" ? "sr-only" : "role"}>
                    {message.role === "assistant" ? agentName : ROLE[message.role]}
                  </h3>
                  {message.content && <div className="body">
                    <Markdown>{message.content}</Markdown>
                  </div>}
                  {message.role === "assistant" && message.content.trim() &&
                    <SaveChatResult key={`${agentKey}:${chain.id}:${message.id}`} agentKey={agentKey} conversationId={chain.id}
                      message={message} disabled={blocked || !ready.storage} onOpenSpace={onOpenSpace} />}
                  {message.attachment_ids?.map((id) => <Attachment key={id} agentKey={agentKey} id={id} />)}
                  {sources && (
                    <footer>
                      <StatusPill>Attachments saved</StatusPill>
                    </footer>
                  )}
                </article>
                {index === lastUser && receipt && (
                  <p className="receipt" data-state={receipt === "Read" ? "read" : undefined} aria-live="polite">
                    {receipt}
                  </p>
                )}
              </Fragment>
            );
          })}
          {streamingDraft ? (
            <article className="message assistant first last streaming" aria-live="polite">
              <h3 className="sr-only">{agentName}</h3>
              <div className="body">
                <Markdown>{streamingDraft}</Markdown>
              </div>
            </article>
          ) : typing && (
            <div className="typing" aria-hidden="true">
              <i />
              <i />
              <i />
            </div>
          )}
        </div>
      </div>
      {(away || query) && <button type="button" className="jump-latest" onClick={jumpToLatest}>
        <ArrowDown size={14} aria-hidden="true" />{find.open ? CLOSE_SEARCH_AND_JUMP : JUMP_TO_LATEST}
      </button>}
      </div>
      {!empty && !companionRailOpen && (
        <div className="chat-perch-bar">
          <div className={`lookout ${(generating || imagePending) ? "working" : ""}`}>
            <button type="button" className="lookout-pet" aria-label={`Open ${agentName}’s card`}
              title={agentName} aria-expanded={card} aria-haspopup="dialog" onClick={toggleCard}>
              <Pet sheet={petSheet} state={mood} size={76} look={mood === "idle"} grounded className="hero-pet" />
            </button>
            <div className="perch-meta desktop-only">
              <span className="lookout-ledge">
                {(generating || imagePending) && <i aria-hidden="true" />}
                {agentName}
              </span>
              {!downloadingChat && presenceText && (
                <span className="companion-presence">{presenceText}</span>
              )}
            </div>
            {!downloadingChat && presenceText && (
              <span className="mobile-only mobile-perch-status">{presenceText}</span>
            )}
            {agentCard}
          </div>
        </div>
      )}
      <Composer
        agentName={agentName}
        attachments={attachments}
        value={draft}
        onChange={setDraft}
        onSend={(generate) => void send(generate)}
        onStop={generating ? () => void cancelRun() : undefined}
        stopping={stopping}
        sending={sending}
        blocked={blocked}
        status={status}
        statusLine={<ChatStatusLine status={statusLine} onFix={onOpenSettings}
          action={statusLine === sleepingStatus ? (
            <button type="button" disabled={wakingEarly} onClick={() => void handleWakeEarly()}>
              {wakingEarly ? "Waking up…" : "Wake up early"}
            </button>
          ) : statusLine === pluginStatus && pluginJob && cancellablePluginJob(pluginJob) ? (
            <button type="button" disabled={stopping} onClick={() => void cancelPluginJob(pluginJob)}>
              {pluginJob.job_kind === "image" ? "Stop picture" : `Stop ${pluginJob.label || pluginJob.job_kind}`}
            </button>
          ) : statusLine === pictureStatus && imageJob && cancellableImage(imageJob) ? (
            <button type="button" disabled={stopping} onClick={() => void cancelImage(imageJob)}>Stop picture</button>
          ) : undefined} />}
        pet={null}
        autoFocus
        inputRef={composerField}
        onDictating={setDictating}
        problem={<ProblemMessage error={error || pollError} about={{ item: "chat" }}
          onRetry={isRetryable(error) ? undefined : reload} retrying={sending || blocked} />}
        unsent={unsentMessage()}
        discarded={discardedMessage.notice}
      />
    </section>
  );
}
