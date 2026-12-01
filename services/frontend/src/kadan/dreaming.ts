import { agentPath, api } from "./api";
import type { PetState } from "./pet";
import type { DreamRunStatus, DreamStage, SleepPhase } from "./types";

export type DreamDomain = "cognitive" | "chat" | "harness";
export type AdapterResetScope = DreamDomain | "all";
export type AdapterStagingStatus = "idle" | "training" | "paused" | "ready_for_judge" | "failed";

export interface HardwareSuitability {
  supported: boolean;
  tier: "full" | "compact" | "unsupported";
  recommended_residual_ffn_dim: 128 | 256 | null;
  recommended_lora_rank: number;
  estimated_training_vram_bytes: number;
  estimated_daytime_vram_bytes: number;
  available_vram_bytes: number | null;
  total_vram_bytes: number | null;
  summary: string;
  recommend_light_dreaming: boolean;
}

export interface DomainWarmupStatus {
  domain: DreamDomain;
  example_count: number;
  minimum_required: number;
  ready: boolean;
  has_active_adapter: boolean;
  active_adapter_id: string | null;
  active_promoted_at: string | null;
  snapshot_count: number;
  needs_rebuild: boolean;
  staging_status: AdapterStagingStatus;
  staging_completed_steps: number;
  staging_total_steps: number;
}

export interface DreamingSettings {
  agent_key: string;
  enabled: boolean;
  sleep_time: string;
  wake_time: string;
  timezone: string | null;
  effective_timezone: string;
  web_curiosity_enabled: boolean;
  deep_dreaming_enabled?: boolean;
  only_when_idle_and_plugged_in?: boolean;
  deferred_until: string | null;
  woken_early_until: string | null;
  needs_cognitive_adapter_rebuild?: boolean;
  needs_chat_adapter_rebuild?: boolean;
  needs_harness_adapter_rebuild?: boolean;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface DreamingSettingsUpdate {
  enabled?: boolean;
  sleep_time?: string;
  wake_time?: string;
  timezone?: string | null;
  web_curiosity_enabled?: boolean;
  deep_dreaming_enabled?: boolean;
  only_when_idle_and_plugged_in?: boolean;
  deferred_until?: string | null;
  clear_deferral?: boolean;
  expected_version?: number;
}

export interface DreamingStatus {
  agent_key: string;
  enabled: boolean;
  phase: SleepPhase;
  active_stage: DreamStage | null;
  active_run_id: string | null;
  active_run_status: DreamRunStatus | null;
  timezone: string;
  next_bedtime_at: string | null;
  next_bedtime_local: string | null;
  next_wake_at: string | null;
  next_wake_local: string | null;
  sleep_window_start: string | null;
  sleep_window_end: string | null;
  minutes_until_bedtime: number | null;
  queued_message_count: number;
  deferred: boolean;
  woken_early: boolean;
  web_curiosity_enabled: boolean;
  deep_dreaming_enabled?: boolean;
  only_when_idle_and_plugged_in?: boolean;
  suitability?: HardwareSuitability | null;
  domains?: DomainWarmupStatus[];
}

export interface DreamingWakeResponse {
  woken: boolean;
  interrupted_run_id: string | null;
  status: DreamingStatus;
}

export interface DreamingRollbackResponse {
  domain: DreamDomain;
  previous_active_id: string | null;
  active_adapter_id: string | null;
  staging_cleared: boolean;
  message: string;
}

export interface DreamingResetHabitsResponse {
  scope: AdapterResetScope;
  cleared_domains: DreamDomain[];
  deactivated_count: number;
  cleared_staging_count: number;
  message: string;
}

export interface DreamJournalEntry {
  id: string;
  agent_key: string;
  sleep_window_start: string;
  sleep_window_end: string;
  status: DreamRunStatus;
  current_stage: DreamStage | null;
  journal_summary: string | null;
  journal_highlights: Record<string, unknown>;
  skip_reason: string | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface DreamJournalPage {
  items: DreamJournalEntry[];
  total: number;
  has_more: boolean;
  next_cursor: string | null;
}

export interface DeepDreamingBadge {
  text: string;
  tone: "ok" | "busy" | "muted";
}

export interface ParsedDreamHighlights {
  chatReflections: number;
  workTakeaways: number;
  memoriesTidied: number;
  topicsRead: string[];
  notices: string[];
  savedExamples: number;
  deepDreamingBadge: DeepDreamingBadge | null;
}

export function getDreamingSettings(agentKey: string): Promise<DreamingSettings> {
  return api<DreamingSettings>(`${agentPath(agentKey)}/dreaming/settings`);
}

export function updateDreamingSettings(
  agentKey: string,
  patch: DreamingSettingsUpdate,
): Promise<DreamingSettings> {
  return api<DreamingSettings>(`${agentPath(agentKey)}/dreaming/settings`, patch, "PUT");
}

export function getDreamingStatus(agentKey: string): Promise<DreamingStatus> {
  return api<DreamingStatus>(`${agentPath(agentKey)}/dreaming/status`);
}

export function wakeAgentEarly(agentKey: string): Promise<DreamingWakeResponse> {
  return api<DreamingWakeResponse>(`${agentPath(agentKey)}/dreaming/wake`, {}, "POST");
}

export function rollbackDreamingDomain(
  agentKey: string,
  domain: DreamDomain,
): Promise<DreamingRollbackResponse> {
  return api<DreamingRollbackResponse>(
    `${agentPath(agentKey)}/dreaming/rollback`,
    { domain },
    "POST",
  );
}

export function resetDreamingHabits(
  agentKey: string,
  scope: AdapterResetScope = "all",
): Promise<DreamingResetHabitsResponse> {
  return api<DreamingResetHabitsResponse>(
    `${agentPath(agentKey)}/dreaming/reset-habits`,
    { scope },
    "POST",
  );
}

export function listDreamJournal(
  agentKey: string,
  options: { limit?: number; cursor?: string | null; status?: DreamRunStatus } = {},
): Promise<DreamJournalPage> {
  const params = new URLSearchParams();
  if (options.limit !== undefined) params.set("limit", String(options.limit));
  if (options.cursor) params.set("cursor", options.cursor);
  if (options.status) params.set("status", options.status);
  const query = params.toString();
  return api<DreamJournalPage>(
    `${agentPath(agentKey)}/dreaming/journal${query ? `?${query}` : ""}`,
  );
}

export function getDreamJournalEntry(agentKey: string, runId: string): Promise<DreamJournalEntry> {
  return api<DreamJournalEntry>(
    `${agentPath(agentKey)}/dreaming/journal/${encodeURIComponent(runId)}`,
  );
}

const CLOCK_24_RE = /^([01]\d|2[0-3]):([0-5]\d)$/;

/** Plain-language check for bedtime and wake-time inputs before saving. */
export function validateSleepSchedule(sleepTime: string, wakeTime: string): string | null {
  if (!CLOCK_24_RE.test(sleepTime.trim())) return "Choose a valid bedtime.";
  if (!CLOCK_24_RE.test(wakeTime.trim())) return "Choose a valid wake time.";
  if (sleepTime.trim() === wakeTime.trim()) return "Bedtime and wake time must be different.";
  return null;
}

/** Converts 24-hour "23:00" or "07:00" into friendly clock text like "11:00 PM" or "7:00 AM". */
export function formatClock24To12(hhmm: string): string {
  const match = CLOCK_24_RE.exec(hhmm.trim());
  if (!match) return hhmm;
  const hour24 = Number(match[1]);
  const minute = match[2];
  const suffix = hour24 >= 12 ? "PM" : "AM";
  const hour12 = hour24 % 12 || 12;
  return `${hour12}:${minute} ${suffix}`;
}

/** Warm banner shown above the chat composer while the agent is asleep. */
export function sleepingBannerText(agentName: string, wakeAtLocal?: string | null): string {
  const until = wakeAtLocal?.trim() ? ` until ${wakeAtLocal.trim()}` : "";
  return `${agentName} is sleeping${until} — messages will be read when they wake up. Scheduled routines still run.`;
}

/** Short presence line for the agent card while drowsy or sleeping. */
export function sleepPresenceLabel(
  sleepPhase: SleepPhase | undefined,
  wakeAtLocal?: string | null,
  dreamingStage?: DreamStage | null,
): string | null {
  if (sleepPhase === "drowsy") return "Getting sleepy";
  if (sleepPhase !== "sleeping") return null;
  const stage = dreamStageLabel(dreamingStage);
  if (wakeAtLocal?.trim()) {
    return stage ? `Sleeping until ${wakeAtLocal.trim()} · ${stage}` : `Sleeping until ${wakeAtLocal.trim()}`;
  }
  return stage ? `Sleeping · ${stage}` : "Sleeping";
}

/** Maps the live sleep phase and dreaming stage to a v3 expressive pet animation. */
export function sleepPetStateFromSnapshot(
  sleepPhase: SleepPhase | undefined,
  dreamingStage?: DreamStage | null,
): PetState | null {
  if (sleepPhase === "drowsy") return "drowsy";
  if (sleepPhase !== "sleeping") return null;
  switch (dreamingStage) {
    case "web_research":
      return "reading";
    case "memory_consolidation":
      return "writing";
    case "day_review":
    case "dataset_curation":
    case "adapter_training":
    case "rollout_gate":
      return "dreaming";
    default:
      return "sleeping";
  }
}

/** Short reaction to play when the agent wakes up from sleep. */
export function wakeReactionForTransition(
  previousPhase: SleepPhase | undefined,
  nextPhase: SleepPhase | undefined,
  wokenEarly: boolean,
): "startled" | "stretching" | null {
  if (previousPhase === "sleeping" && nextPhase === "awake") {
    return wokenEarly ? "startled" : "stretching";
  }
  return null;
}

export function dreamStageLabel(stage: DreamStage | null | undefined): string | null {
  switch (stage) {
    case "day_review":
      return "Reviewing the day";
    case "memory_consolidation":
      return "Tidying memories";
    case "web_research":
      return "Reading the web";
    case "dataset_curation":
      return "Wrapping up notes";
    case "adapter_training":
      return "Learning overnight";
    case "rollout_gate":
      return "Checking overnight updates";
    default:
      return null;
  }
}

export function dreamDomainLabel(domain: DreamDomain): string {
  switch (domain) {
    case "cognitive":
      return "Thinking & learning";
    case "chat":
      return "Chat habits & learned topics";
    case "harness":
      return "Coding habits & technical topics";
  }
}

/** Gentle plain-language warmup or multi-night progress note for Settings. */
export function summarizeDeepDreamingProgress(status: DreamingStatus | null): string | null {
  const domains = status?.domains;
  if (!domains || domains.length === 0) return null;

  const inProgress = domains.find(
    (item) =>
      (item.staging_status === "training" || item.staging_status === "paused") &&
      item.staging_total_steps > 0,
  );
  if (inProgress) {
    const pct = Math.min(
      99,
      Math.max(1, Math.round((inProgress.staging_completed_steps / inProgress.staging_total_steps) * 100)),
    );
    return `Overnight learning is in progress for ${dreamDomainLabel(inProgress.domain)} (${pct}% complete) and will continue over the next few nights.`;
  }

  const readyToCheck = domains.find((item) => item.staging_status === "ready_for_judge");
  if (readyToCheck) {
    return `An overnight update for ${dreamDomainLabel(readyToCheck.domain)} is ready for its next self-check.`;
  }

  const anyReadyOrActive = domains.some((item) => item.ready || item.has_active_adapter);
  if (!anyReadyOrActive) {
    return "Still getting to know you — deeper overnight learning begins automatically once you've chatted a bit more.";
  }

  return null;
}

export function dreamRunStatusLabel(status: DreamRunStatus): string {
  switch (status) {
    case "running":
      return "Dreaming";
    case "paused":
      return "Paused";
    case "completed":
      return "Finished";
    case "interrupted":
      return "Woke up early";
    case "skipped":
      return "Skipped";
    case "failed":
      return "Couldn't finish";
  }
}

export function dreamRunStatusTone(
  status: DreamRunStatus,
): "ok" | "busy" | "muted" | "warn" | "problem" {
  switch (status) {
    case "completed":
      return "ok";
    case "running":
      return "busy";
    case "paused":
    case "interrupted":
      return "warn";
    case "failed":
      return "problem";
    case "skipped":
      return "muted";
  }
}

/** Friendly plain-language reason when a night was skipped or interrupted. */
export function dreamSkipReasonText(reason: string | null | undefined): string | null {
  if (!reason?.trim()) return null;
  switch (reason.trim()) {
    case "offline":
    case "host_offline":
    case "computer_asleep":
      return "Skipped because this computer was offline or asleep during bedtime.";
    case "wake_early":
      return "Woke up early at your request.";
    case "wake_cutoff":
      return "Wrapped up when it was time to wake up.";
    case "deferred":
      return "Skipped because bedtime was pushed back for the night.";
    default:
      return reason.trim();
  }
}

/** Formats a night's sleep window as a calm date heading and local clock range. */
export function formatDreamNightWindow(
  windowStart: string,
  windowEnd: string,
  timezone?: string | null,
): { heading: string; range: string } {
  const start = new Date(windowStart);
  const end = new Date(windowEnd);
  if (Number.isNaN(start.getTime())) {
    return { heading: "Overnight", range: "" };
  }
  const tzOpt = timezone ? { timeZone: timezone } : {};
  let heading: string;
  try {
    heading = `Night of ${start.toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
      ...tzOpt,
    })}`;
  } catch {
    heading = `Night of ${start.toLocaleDateString(undefined, { month: "short", day: "numeric" })}`;
  }
  if (Number.isNaN(end.getTime())) {
    return { heading, range: "" };
  }
  const timeFmt = (date: Date) => {
    try {
      return date.toLocaleTimeString(undefined, {
        hour: "numeric",
        minute: "2-digit",
        ...tzOpt,
      });
    } catch {
      return date.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
    }
  };
  return { heading, range: `${timeFmt(start)} – ${timeFmt(end)}` };
}

function asCount(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? Math.floor(value)
    : 0;
}

function asStringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
    .map((item) => item.trim());
}

function parseDeepDreamingBadge(raw: unknown): DeepDreamingBadge | null {
  if (!raw || typeof raw !== "object") return null;
  const info = raw as Record<string, unknown>;
  const promoted = info.promoted_domain;
  if (promoted === "cognitive" || promoted === "chat" || promoted === "harness") {
    return {
      text: `Deep Dreaming updated ${dreamDomainLabel(promoted)}`,
      tone: "ok",
    };
  }
  const discarded = info.discarded_domain;
  if (discarded === "cognitive" || discarded === "chat" || discarded === "harness") {
    return {
      text: "Deep Dreaming skipped an update to protect quality",
      tone: "muted",
    };
  }
  const trainStatus = info.training_status;
  if (trainStatus === "paused") {
    return {
      text: "Deep Dreaming made overnight progress",
      tone: "busy",
    };
  }
  if (trainStatus === "warming_up") {
    return {
      text: "Deep Dreaming is still getting to know you",
      tone: "muted",
    };
  }
  return null;
}

/** Normalizes raw journal_highlights into typed plain-language fields for display. */
export function parseDreamHighlights(raw: Record<string, unknown> | null | undefined): ParsedDreamHighlights {
  const data = raw && typeof raw === "object" ? raw : {};
  const datasetCounts = data.dataset_counts;
  let savedExamples = 0;
  if (datasetCounts && typeof datasetCounts === "object") {
    for (const count of Object.values(datasetCounts as Record<string, unknown>)) {
      savedExamples += asCount(count);
    }
  }
  return {
    chatReflections: asCount(data.chat_reflections),
    workTakeaways: asCount(data.work_takeaways),
    memoriesTidied: asCount(data.memories_tidied),
    topicsRead: asStringList(data.topics_read),
    notices: asStringList(data.notices),
    savedExamples,
    deepDreamingBadge: parseDeepDreamingBadge(data.deep_dreaming),
  };
}
