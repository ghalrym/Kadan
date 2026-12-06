import type { AgentRun, Asset, ImageJob, Message, PluginJob, Resource, SleepPhase, Status } from "./types.ts";
import type { SettingsSectionId } from "./settings/sections.ts";

export type MessageReceipt = "Sending…" | "Delivered" | "Read";

export const activeRun = (run: AgentRun) => run.status === "queued" || run.status === "running";
export const cancellableImage = (job: ImageJob) => job.status === "queued" || job.status === "running";
export const cancellablePluginJob = (job: PluginJob) => job.status === "queued" || job.status === "running";

export function isModelReadyForRead(hikari: Status["hikari"] | undefined): boolean {
  return hikari?.state === "ready" && hikari.model_state === "ready";
}

export function currentResponseOutcome(conversation: Resource, runs: AgentRun[]): AgentRun | undefined {
  const latest = runs.filter(run => run.conversation_id === conversation.id).at(-1);
  if (!latest || latest.status !== "cancelled") return;
  const lastUser = conversation.messages.filter(message => message.role === "user").at(-1);
  if (lastUser && latest.trigger_message_id !== lastUser.id && lastUser.created_at > latest.created_at) return;
  return latest;
}

export function messageReceipt(
  conversationId: string,
  visible: Message[],
  lastUserIndex: number,
  outgoing: Message | null,
  runs: AgentRun[],
  hikari: Status["hikari"] | undefined,
  runsLoaded = true,
): MessageReceipt | null {
  if (lastUserIndex < 0) return null;
  const lastUser = visible[lastUserIndex];
  if (!lastUser) return null;
  if (lastUser === outgoing) return "Sending…";
  if (!runsLoaded) return null;

  const modelReady = isModelReadyForRead(hikari);
  const readByRun = runs.some((run) => {
    if (run.conversation_id !== conversationId) return false;
    if (run.trigger_message_id !== lastUser.id) return false;
    if (run.status === "completed") return !run.error;
    if (run.status === "running") return Boolean(run.read_at) && modelReady;
    return false;
  });

  return readByRun ? "Read" : "Delivered";
}

/** The one status line above the chat's message box. */
export interface ChatStatus {
  text: string;
  tone: "busy" | "warn" | "muted" | "sleep";
  /** Service text, shown only under Details. */
  detail?: string;
  /** The way forward, opened in Settings. */
  fix?: ChatFix;
  /** Real download progress, when the chat model is downloading. */
  progress?: { done: number; total: number };
}
export type ChatFix = "set-up" | "finish-setup" | "ai-models" | "advanced" | "progress";
export const CHAT_FIX_LABEL: Record<ChatFix, string> = {
  progress: "See progress",
  "set-up": "Set up chat",
  "finish-setup": "Finish setup",
  "ai-models": "Open AI models",
  advanced: "Open Advanced",
};
/** The Settings section each fix opens. */
export const CHAT_FIX_SECTION: Record<ChatFix, SettingsSectionId> = {
  progress: "ai-models",
  "set-up": "ai-models",
  "finish-setup": "ai-models",
  "ai-models": "ai-models",
  advanced: "advanced",
};

export const gettingReady = (name: string) => `${name} is getting ready…`;
export const needsHelp = (name: string) => `${name} needs your help to reply.`;
export const replying = (name: string) => `${name} is replying…`;
export const cantReachStorage = (name: string) => `${name} can't reach its memories and chats right now.`;
export const needsChatModel = (name: string) => `${name} needs its chat AI model before it can reply.`;
export const chatModelStopped = (name: string) => `The chat AI model didn't finish downloading, so ${name} can't reply yet.`;
export const modelsNotRunning = (name: string) => `${name} can't reply because its AI models aren't running.`;
export const chatModelDownloading = (name: string) => `${name} can chat as soon as its download finishes. Notes you leave now are kept.`;

/**
 * Whether the agent can reply at all; null once it can, or before status has loaded. The agent
 * chat is for people without a technical background, so each status says what is missing in
 * plain words and leaves the service's own text to Settings › Advanced › Troubleshooting.
 */
export function readinessStatus(name: string, status: Status | null): ChatStatus | null {
  if (!status) return null;
  if (status.tsuchi.state !== "ready")
    return { text: cantReachStorage(name), tone: "warn", fix: "advanced" };
  const hikari = status.hikari;
  if (hikari.state === "ready") return null;
  if (hikari.state === "model_required") {
    if (hikari.download_state === "downloading") {
      const progress = hikari.downloaded_bytes != null && hikari.total_bytes
        ? { done: hikari.downloaded_bytes, total: hikari.total_bytes }
        : undefined;
      return { text: chatModelDownloading(name), tone: "busy", fix: "progress", ...(progress ? { progress } : {}) };
    }
    const underway = hikari.download_state === "failed" || hikari.download_state === "cancelled"
      || hikari.download_state === "cancelling";
    return underway
      ? { text: chatModelStopped(name), tone: "warn", fix: "finish-setup" }
      : { text: needsChatModel(name), tone: "warn", fix: "set-up" };
  }
  return { text: modelsNotRunning(name), tone: "warn", fix: "ai-models" };
}

/** Warm banner while the agent is sleeping and holding chat messages until wake-up. */
export function sleepStatus(
  name: string,
  sleepPhase: SleepPhase | undefined,
  wakeAtLocal?: string | null,
): ChatStatus | null {
  if (sleepPhase !== "sleeping") return null;
  const until = wakeAtLocal?.trim() ? ` until ${wakeAtLocal.trim()}` : "";
  return {
    text: `${name} is sleeping${until} — messages will be read when they wake up. Scheduled routines still run.`,
    tone: "sleep",
  };
}

/** Progress of the agent's reply, once per chat; null when nothing is on its way. */
export function replyStatus(
  name: string,
  runs: AgentRun[],
  hikari: Status["hikari"] | undefined,
  sleepPhase?: SleepPhase,
): ChatStatus | null {
  if (!runs.some(activeRun)) return null;
  const hasRunning = runs.some((run) => run.status === "running");
  if (sleepPhase === "sleeping" && !hasRunning) return null;
  if (hikari?.state === "model_required" && hikari.download_state === "downloading")
    return { text: gettingReady(name), tone: "busy" };
  if (!hasRunning) return { text: gettingReady(name), tone: "busy" };
  if (hikari?.state === "ready" && hikari.model_state === "loading") return { text: gettingReady(name), tone: "busy" };
  return { text: replying(name), tone: "busy" };
}

export function imageStatus(job: ImageJob): ChatStatus | null {
  switch (job.status) {
    case "queued":
    case "running": return { text: "Making your picture…", tone: "busy" };
    case "cancelling": return { text: "Stopping your picture…", tone: "busy" };
    case "cancelled": return { text: "Picture stopped.", tone: "muted" };
    case "failed": return { text: "Couldn't make your picture.", tone: "warn", detail: job.error || undefined };
    case "completed": return job.delivered_message_id ? null : { text: "Adding your picture to the chat…", tone: "busy" };
  }
}

export const REPLY_STOPPED: ChatStatus = { text: "Reply stopped.", tone: "muted" };

function capitalize(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) return "Task";
  return trimmed[0].toUpperCase() + trimmed.slice(1);
}

export function pluginJobStatus(job: PluginJob): ChatStatus | null {
  if (job.job_kind === "image") {
    switch (job.status) {
      case "queued":
      case "running": return { text: "Making your picture…", tone: "busy" };
      case "cancelling": return { text: "Stopping your picture…", tone: "busy" };
      case "cancelled": return { text: "Picture stopped.", tone: "muted" };
      case "failed": return { text: "Couldn't make your picture.", tone: "warn", detail: job.error || undefined };
      case "completed": return job.delivered_message_id ? null : { text: "Adding your picture to the chat…", tone: "busy" };
    }
  }
  const rawLabel = (job.label || job.job_kind || "task").trim();
  const titled = capitalize(rawLabel);
  switch (job.status) {
    case "queued":
    case "running": return { text: `Making your ${rawLabel}…`, tone: "busy" };
    case "cancelling": return { text: `Stopping your ${rawLabel}…`, tone: "busy" };
    case "cancelled": return { text: `${titled} stopped.`, tone: "muted" };
    case "failed": return { text: `Couldn't make your ${rawLabel}.`, tone: "warn", detail: job.error || undefined };
    case "completed": return job.delivered_message_id ? null : { text: `Adding your ${rawLabel} to the chat…`, tone: "busy" };
  }
}

function isAfter(a: string | undefined, b: string | undefined): boolean {
  if (!a || !b) return false;
  const ta = Date.parse(a);
  const tb = Date.parse(b);
  if (Number.isFinite(ta) && Number.isFinite(tb)) return ta > tb;
  return a > b;
}

export function visibleImageJobs(conversation: Resource, images: ImageJob[]): ImageJob[] {
  const scoped = images.filter((job) => job.conversation_id === conversation.id);
  const lastUser = conversation.messages.filter((message) => message.role === "user").at(-1);
  return scoped.filter((job, index) => {
    if (!imageStatus(job)) return false;
    if (job.status !== "failed" && job.status !== "cancelled") return true;
    const supersededByJob = scoped.some(
      (other, otherIndex) =>
        other.id !== job.id &&
        (isAfter(other.created_at, job.created_at) ||
          (other.created_at === job.created_at && otherIndex > index)),
    );
    if (supersededByJob) return false;
    const settledAt = job.updated_at || job.created_at;
    if (lastUser && isAfter(lastUser.created_at, settledAt)) return false;
    return true;
  });
}

export function visiblePluginJobs(conversation: Resource, jobs: PluginJob[]): PluginJob[] {
  const scoped = jobs.filter((job) => job.conversation_id === conversation.id);
  const lastUser = conversation.messages.filter((message) => message.role === "user").at(-1);
  return scoped.filter((job, index) => {
    if (!pluginJobStatus(job)) return false;
    if (job.status !== "failed" && job.status !== "cancelled") return true;
    const supersededByJob = scoped.some(
      (other, otherIndex) =>
        other.id !== job.id &&
        other.plugin_slug === job.plugin_slug &&
        (isAfter(other.created_at, job.created_at) ||
          (other.created_at === job.created_at && otherIndex > index)),
    );
    if (supersededByJob) return false;
    const settledAt = job.updated_at || job.created_at;
    if (lastUser && isAfter(lastUser.created_at, settledAt)) return false;
    return true;
  });
}

export function isImageAsset(asset: Asset): boolean {
  return asset.is_image && asset.media_type.startsWith("image/");
}

/** A poll can finish after a newer send; never replace confirmed messages with an older snapshot. */
export function latestConversation(current: Resource, incoming: Resource): Resource {
  return current.id === incoming.id && incoming.version > current.version ? incoming : current;
}
