import { api } from "./api";
import type { StatusTone } from "./ui";

export type WorkBucket = "default" | "working" | "snoozed" | "settled";
export type WorkPermissionMode = "ask" | "full_auto";

export interface WorkSettings {
  default_permission_mode: WorkPermissionMode;
  max_subagent_depth?: number;
  prefer_kadan_subagents?: boolean;
  updated_at: string | null;
}

export interface WorkSettingsUpdate {
  default_permission_mode?: WorkPermissionMode;
  max_subagent_depth?: number;
  prefer_kadan_subagents?: boolean;
}

export function permissionModeOf(
  options: Record<string, unknown> | null | undefined,
  fallback: WorkPermissionMode = "full_auto",
): WorkPermissionMode {
  if (options?.permission_mode === "ask") return "ask";
  if (options?.permission_mode === "full_auto") return "full_auto";
  return fallback;
}
export type WorkRunStatus =
  | "idle"
  | "preparing"
  | "queued"
  | "running"
  | "waiting"
  | "completed"
  | "failed"
  | "interrupted"
  | "cancelled";

export type WorkMachineRole = "host" | "remote";
export type WorkMachineOS = "linux" | "windows" | "macos";
export type WorkMachineStatus = "online" | "offline";

export interface WorkMachine {
  id: string;
  display_name: string;
  role: WorkMachineRole;
  os: WorkMachineOS;
  hostname: string;
  app_version: string;
  status: WorkMachineStatus;
  online: boolean;
  harnesses: WorkHarness[];
  last_seen_at: string;
  created_at: string;
  updated_at: string;
  version: number;
}

export interface WorkProject {
  id: string;
  title: string;
  root_path: string;
  machine_id?: string | null;
  machine_name?: string | null;
  machine_online?: boolean;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface WorkPendingRequest {
  id: string;
  kind: "question" | "approval";
  title: string;
  prompt: string;
  options: Record<string, unknown>[];
  tool_name: string | null;
  arguments: Record<string, unknown> | null;
  status: "pending" | "answered" | "cancelled";
  response: Record<string, unknown> | null;
  created_at: string;
  resolved_at: string | null;
}

export interface WorkThread {
  id: string;
  client_request_id: string | null;
  project_id: string;
  machine_id?: string | null;
  machine_name?: string | null;
  machine_online?: boolean;
  title: string;
  harness: string;
  model: string | null;
  model_options: Record<string, unknown>;
  run_status: WorkRunStatus;
  bucket: WorkBucket;
  snoozed_until: string | null;
  origin_agent_key: string | null;
  origin_conversation_id: string | null;
  origin_run_id: string | null;
  origin_participant_id?: string | null;
  parent_thread_id?: string | null;
  parent_run_id?: string | null;
  subagent_role?: string | null;
  subagent_depth?: number;
  subagent_count?: number;
  active_subagent_count?: number;
  harness_session_id: string | null;
  pending_requests: WorkPendingRequest[];
  error: string | null;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface WorkRun {
  id: string;
  thread_id: string;
  ordinal: number;
  mode: "send" | "steer" | "queue";
  prompt: string;
  images?: string[];
  status: WorkRunStatus;
  error: string | null;
  final_message: string | null;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface WorkActivityItem {
  id: string;
  thread_id: string;
  position: number;
  run_id: string | null;
  kind:
    | "user_message"
    | "assistant_message"
    | "reasoning"
    | "tool_call"
    | "tool_result"
    | "file_change"
    | "pending_request"
    | "status"
    | "error";
  text: string;
  data: Record<string, unknown>;
  created_at: string;
}

export interface WorkThreadDetail {
  thread: WorkThread;
  project: WorkProject | null;
  runs: WorkRun[];
  activity: WorkActivityItem[];
  children?: WorkThread[];
  ancestors?: WorkThread[];
}

export interface WorkHarnessModel {
  id: string;
  label: string;
  description: string;
  options: Record<string, string[]>;
  default_options?: Record<string, string>;
  available?: boolean;
  unavailable_reason?: string | null;
}

export interface WorkHarnessAuth {
  status:
    | "ready"
    | "sign_in_required"
    | "starting"
    | "waiting"
    | "verifying"
    | "unavailable"
    | "not_connected"
    | "error";
  login_method: "device_code" | "oauth_code" | "api_key" | "browser" | "local" | "none";
  authorize_url: string | null;
  user_code: string | null;
  needs_code: boolean;
  account_label: string | null;
  message: string;
}

export interface WorkHarness {
  id: string;
  display_name: string;
  description: string;
  installed: boolean;
  auth_source?: "kadan" | "local" | "server" | "none" | null;
  auth: WorkHarnessAuth;
  models: WorkHarnessModel[];
  default_model: string | null;
  supports_steer: boolean;
  supports_resume: boolean;
  supports_approvals: boolean;
  supports_questions: boolean;
  supports_images?: boolean;
}

export interface FilesystemRoot {
  name: string;
  path: string;
}

export interface FilesystemEntry {
  name: string;
  path: string;
  is_git_repo?: boolean;
}

export interface FilesystemBrowseResponse {
  current_path: string;
  parent_path: string | null;
  entries: FilesystemEntry[];
  roots?: FilesystemRoot[];
  machine_id?: string | null;
}

export interface WorkBuckets {
  default: WorkThread[];
  working: WorkThread[];
  snoozed: WorkThread[];
  settled: WorkThread[];
}

export function groupThreadsByBucket(threads: WorkThread[], settledQuery = ""): WorkBuckets {
  const buckets: WorkBuckets = { default: [], working: [], snoozed: [], settled: [] };
  const needle = settledQuery.trim().toLowerCase();
  for (const thread of threads) {
    if (thread.bucket === "settled") {
      if (!needle || thread.title.toLowerCase().includes(needle) || thread.harness.toLowerCase().includes(needle)) {
        buckets.settled.push(thread);
      }
    } else if (thread.bucket === "working") {
      buckets.working.push(thread);
    } else if (thread.bucket === "snoozed") {
      buckets.snoozed.push(thread);
    } else {
      buckets.default.push(thread);
    }
  }
  return buckets;
}

export function isThreadActive(status: WorkRunStatus): boolean {
  return status === "preparing" || status === "queued" || status === "running" || status === "waiting";
}

export function pendingRequestsFor(thread: WorkThread): WorkPendingRequest[] {
  return thread.pending_requests.filter((req) => req.status === "pending");
}

export interface WorkContextUsage {
  used: number;
  limit: number;
  percent: number;
}

/** Latest context window usage reported in thread telemetry, if any. */
export function extractContextUsage(items: WorkActivityItem[]): WorkContextUsage | null {
  for (let i = items.length - 1; i >= 0; i--) {
    const telemetry = items[i]?.data?.telemetry;
    if (!telemetry || typeof telemetry !== "object") continue;
    const t = telemetry as Record<string, unknown>;
    const limit = Number(t.context_limit);
    const used = Number(t.stored_tokens ?? t.prompt_tokens);
    if (!Number.isFinite(limit) || limit <= 0 || !Number.isFinite(used) || used < 0) continue;
    const percent = Math.min(100, Math.max(0, Math.round((used / limit) * 100)));
    return { used, limit, percent };
  }
  return null;
}

/** Context use at which a task shows "This task is getting long." */
export const CONTEXT_NEARLY_FULL_PERCENT = 80;

export function isContextNearlyFull(usage: WorkContextUsage | null): boolean {
  return Boolean(usage && usage.percent >= CONTEXT_NEARLY_FULL_PERCENT);
}

/** Merge existing and incoming activity slices by id, ordered by position ascending. */
export function mergeWorkActivity(
  existing: WorkActivityItem[],
  incoming: WorkActivityItem[],
): WorkActivityItem[] {
  if (existing.length === 0) return incoming;
  if (incoming.length === 0) return existing;
  const byId = new Map<string, { item: WorkActivityItem; order: number }>();
  let order = 0;
  for (const item of existing) {
    byId.set(item.id, { item, order: order++ });
  }
  for (const item of incoming) {
    const prev = byId.get(item.id);
    byId.set(item.id, { item, order: prev ? prev.order : order++ });
  }
  const merged = Array.from(byId.values());
  merged.sort((a, b) => {
    const posA = typeof a.item.position === "number" ? a.item.position : Number.NaN;
    const posB = typeof b.item.position === "number" ? b.item.position : Number.NaN;
    if (Number.isFinite(posA) && Number.isFinite(posB) && posA !== posB) {
      return posA - posB;
    }
    return a.order - b.order;
  });
  return merged.map((entry) => entry.item);
}

/** Hide internal telemetry status rows and merge adjacent reasoning items from the same run. */
export function coalesceWorkActivity(items: WorkActivityItem[]): WorkActivityItem[] {
  const result: WorkActivityItem[] = [];
  for (const item of items) {
    if (item.kind === "status" && (Boolean(item.data?.telemetry) || !item.text.trim())) {
      continue;
    }
    const prev = result[result.length - 1];
    if (
      item.kind === "reasoning" &&
      prev &&
      prev.kind === "reasoning" &&
      prev.run_id === item.run_id
    ) {
      const streaming = Boolean(item.data?.streaming);
      result[result.length - 1] = {
        ...prev,
        text: prev.text + item.text,
        data: streaming ? { ...prev.data, streaming: true } : { ...prev.data, streaming: false },
      };
      continue;
    }
    result.push(item);
  }
  return result;
}

/** First non-empty line of a reasoning block, trimmed for collapsed summaries. */
export function reasoningPreview(text: string): string {
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line) return line;
  }
  return "";
}

/** The last part of a file path, for either separator. */
export function fileNameOf(path: unknown): string {
  if (typeof path !== "string") return "";
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] ?? "";
}

export type ToolAction = "command" | "read" | "edit" | "search" | "web" | "plan" | "other";

function toolArguments(data: Record<string, unknown> | undefined): Record<string, unknown> {
  const args = data?.arguments;
  return args && typeof args === "object" && !Array.isArray(args) ? (args as Record<string, unknown>) : {};
}

function toolFilePath(args: Record<string, unknown>): string {
  for (const key of ["file_path", "path", "notebook_path", "filename"]) {
    if (typeof args[key] === "string" && args[key]) return args[key] as string;
  }
  return "";
}

/** What kind of thing a tool step did, for its icon and summary. */
export function classifyTool(toolName: string, args: Record<string, unknown> = {}): ToolAction {
  const name = toolName.trim().toLowerCase();
  const command = args.command;
  if (typeof command === "string" || Array.isArray(command)) return "command";
  if (/^(bash|shell|local_shell|run_command|exec|execute|terminal|commandexecution)$/.test(name)) return "command";
  if (/web|fetch|browse|url/.test(name)) return "web";
  if (/^(read|view|cat)\b|read_file|view_image|notebookread/.test(name)) return "read";
  if (/todo|plan/.test(name)) return "plan";
  if (/edit|write|patch|create_file|str_replace/.test(name)) return "edit";
  if (/grep|glob|search|find|^ls\b|^list/.test(name)) return "search";
  return "other";
}

/** A plain summary of a finished tool step, such as "Ran a command" or "Read app.ts". */
export function describeToolStep(toolName: string, args: Record<string, unknown> = {}): string {
  const lower = toolName
    .trim()
    .toLowerCase()
    .replace(/^(?:mcp__)?kadan_work(?:__|\/|:)/, "");
  if (lower === "list_capabilities") {
    return "Checked available coding tools";
  }
  if (lower === "delegate_task") {
    const title = typeof args.title === "string" && args.title.trim() ? args.title.trim() : "";
    return title ? `Started helper: ${title}` : "Started a helper";
  }
  if (lower === "task_status") {
    return "Checked helper progress";
  }
  if (lower === "message_task") {
    return "Messaged a helper";
  }
  if (lower === "cancel_task") {
    return "Stopped a helper";
  }
  if (lower === "run_subagents") {
    const tasks = Array.isArray(args.tasks) ? args.tasks : [];
    return tasks.length === 1 ? "Started a helper" : `Started ${tasks.length || "parallel"} helpers`;
  }
  if (lower === "answer_subagents") {
    const answers = Array.isArray(args.answers) ? args.answers : [];
    return answers.length === 1 ? "Answered a helper" : `Answered ${answers.length || "paused"} helpers`;
  }
  if (lower === "message_subagent") {
    const id = typeof args.id === "string" && args.id.trim() ? args.id.trim() : "";
    return id ? `Followed up with ${id}` : "Messaged a helper";
  }
  if (lower === "cancel_subagent") {
    const id = typeof args.id === "string" && args.id.trim() ? args.id.trim() : "";
    return id ? `Stopped ${id}` : "Stopped a helper";
  }
  if (lower === "ask_parent") {
    return "Asked coordinator";
  }
  const file = fileNameOf(toolFilePath(args));
  switch (classifyTool(toolName, args)) {
    case "command":
      return "Ran a command";
    case "read":
      return file ? `Read ${file}` : "Read a file";
    case "edit":
      return file ? `Edited ${file}` : "Edited a file";
    case "search":
      return "Searched files";
    case "web":
      return "Looked online";
    case "plan":
      return "Updated the plan";
    default:
      return "Used a tool";
  }
}

/**
 * The concrete thing behind a tool step, shown beside its summary so the feed reads like a log:
 * the command it ran, the pattern it searched, or the address it opened. File steps already name
 * their file in the summary.
 */
export function toolStepDetail(_toolName: string, args: Record<string, unknown> = {}): string {
  const command = args.command;
  if (Array.isArray(command)) return command.map(String).join(" ");
  if (typeof command === "string") return command;
  for (const key of ["pattern", "query", "url", "glob"]) {
    if (typeof args[key] === "string" && args[key]) return args[key] as string;
  }
  return "";
}

/** The same summary while the step is still running: "Running a command", "Reading app.ts". */
export function runningStepSummary(summary: string): string {
  const swaps: [RegExp, string][] = [
    [/^Ran /, "Running "],
    [/^Read /, "Reading "],
    [/^Edited /, "Editing "],
    [/^Searched /, "Searching "],
    [/^Looked online$/, "Looking online"],
    [/^Updated the plan$/, "Updating the plan"],
    [/^Used a tool$/, "Using a tool"],
    [/^Started /, "Starting "],
  ];
  for (const [pattern, replacement] of swaps) if (pattern.test(summary)) return summary.replace(pattern, replacement);
  return summary;
}

/** The plain question on an approval card, such as "Allow Codex to run a command?" */
export function approvalQuestion(
  request: Pick<WorkPendingRequest, "tool_name" | "arguments">,
  codingTool?: string | null,
): string {
  const who = codingTool?.trim() || "the coding tool";
  const args = request.arguments ?? {};
  const file = fileNameOf(toolFilePath(args));
  const action = (() => {
    switch (classifyTool(request.tool_name ?? "", args)) {
      case "command":
        return "run a command";
      case "read":
        return file ? `read ${file}` : "read a file";
      case "edit":
        return file ? `edit ${file}` : "edit a file";
      case "search":
        return "search your files";
      case "web":
        return "look online";
      default:
        return "continue";
    }
  })();
  return `Allow ${who} to ${action}?`;
}

function fileVerb(changeType: unknown): "Created" | "Deleted" | "Edited" {
  const kind = String(changeType ?? "").toLowerCase();
  if (/^(add|added|create|created|new)$/.test(kind)) return "Created";
  if (/^(delete|deleted|remove|removed)$/.test(kind)) return "Deleted";
  return "Edited";
}

/** A plain summary of changed files: "Edited app.ts", "Created 2 files", "Changed 3 files". */
export function describeFileChanges(items: Pick<WorkActivityItem, "data">[]): string {
  if (items.length === 0) return "Changed files";
  const verbs = new Set(items.map((item) => fileVerb(item.data?.change_type)));
  const verb = verbs.size === 1 ? Array.from(verbs)[0] : "Changed";
  if (items.length === 1) {
    const name = fileNameOf(items[0].data?.file_path);
    return name ? `${verb} ${name}` : `${verb} a file`;
  }
  return `${verb} ${items.length} files`;
}

/** "1 step", "3 steps". */
export function stepCountLabel(count: number): string {
  return `${count} ${count === 1 ? "step" : "steps"}`;
}

export interface WorkChangeStats {
  files: number;
  added: number;
  removed: number;
}

/**
 * How much a turn changed: distinct files touched and lines added or removed, read from the
 * coding tool's file-change diffs. Null when the turn changed no files.
 */
export function turnChangeStats(turn: Pick<WorkTurn, "steps">): WorkChangeStats | null {
  const files = new Set<string>();
  let added = 0;
  let removed = 0;
  for (const step of turn.steps) {
    for (const item of step.items) {
      if (item.kind !== "file_change") continue;
      const path = typeof item.data.file_path === "string" ? item.data.file_path : item.id;
      files.add(path);
      for (const line of item.text.split(/\r?\n/)) {
        if (line.startsWith("+++") || line.startsWith("---")) continue;
        if (line.startsWith("+")) added += 1;
        else if (line.startsWith("-")) removed += 1;
      }
    }
  }
  return files.size > 0 ? { files: files.size, added, removed } : null;
}

export type WorkStepKind = "action" | "files" | "thinking" | "message" | "note";

/** One row inside a turn's collapsed progress. */
export interface WorkStep {
  id: string;
  kind: WorkStepKind;
  /** Plain one-line summary; empty for thinking and messages, which render their own text. */
  summary: string;
  /** The command, path or pattern behind the summary, shown in code beside it; empty when there is none. */
  detail: string;
  /** For tool steps, what kind of thing the tool did. */
  action?: ToolAction;
  /** The original activity rows, shown when the step is opened. */
  items: WorkActivityItem[];
  failed: boolean;
}

export type SubagentState =
  | "queued"
  | "running"
  | "waiting_for_parent"
  | "completed"
  | "failed"
  | "cancelled";

/** Live status snapshot of one Kadan Harness subagent within a turn. */
export interface SubagentSnapshot {
  id: string;
  parentId: string | null;
  depth: number;
  role: string;
  wave: number;
  status: SubagentState;
  model: string | null;
  ownedPaths: string[];
  dependsOn: string[];
  filesChanged: string[];
  question: string | null;
  answer: string | null;
  summary: string | null;
  error: string | null;
}

/** One request and everything the coding tool did for it. */
export interface WorkTurn {
  id: string;
  runId: string | null;
  prompt: WorkActivityItem | null;
  /** Messages sent as live updates while this turn ran. */
  updates: WorkActivityItem[];
  steps: WorkStep[];
  /** Actions and file changes; thinking, notes and in-between messages are not counted. */
  stepCount: number;
  /** Live and finished subagents launched during this turn. */
  subagents: SubagentSnapshot[];
  /** The coding tool's closing messages, shown below the progress line. */
  replies: WorkActivityItem[];
  problems: WorkActivityItem[];
}

function asStringList(value: unknown): string[] {
  return Array.isArray(value) ? value.map((v) => String(v)).filter(Boolean) : [];
}

function extractTurnSubagents(items: WorkActivityItem[]): SubagentSnapshot[] {
  const byId = new Map<string, SubagentSnapshot>();
  const order: string[] = [];

  const upsert = (raw: Record<string, unknown>) => {
    const id = typeof raw.id === "string" ? raw.id.trim() : "";
    if (!id) return;
    let cur = byId.get(id);
    if (!cur) {
      cur = {
        id,
        parentId: typeof raw.parent_id === "string" && raw.parent_id ? raw.parent_id : null,
        depth: typeof raw.depth === "number" && raw.depth > 0 ? raw.depth : 1,
        role: typeof raw.role === "string" && raw.role ? raw.role : "coder",
        wave: typeof raw.wave === "number" && raw.wave >= 0 ? raw.wave : 0,
        status: "queued",
        model: typeof raw.model === "string" && raw.model ? raw.model : null,
        ownedPaths: [],
        dependsOn: [],
        filesChanged: [],
        question: null,
        answer: null,
        summary: null,
        error: null,
      };
      byId.set(id, cur);
      order.push(id);
    }
    if (typeof raw.parent_id === "string" && raw.parent_id) cur.parentId = raw.parent_id;
    if (typeof raw.depth === "number" && raw.depth > 0) cur.depth = raw.depth;
    if (typeof raw.role === "string" && raw.role) cur.role = raw.role;
    if (typeof raw.wave === "number" && raw.wave >= 0) cur.wave = raw.wave;
    if (typeof raw.model === "string" && raw.model) cur.model = raw.model;
    if (
      typeof raw.status === "string" &&
      ["queued", "running", "waiting_for_parent", "completed", "failed", "cancelled"].includes(raw.status)
    ) {
      cur.status = raw.status as SubagentState;
    }
    const owned = asStringList(raw.owned_paths);
    if (owned.length > 0) cur.ownedPaths = owned;
    const deps = asStringList(raw.depends_on);
    if (deps.length > 0) cur.dependsOn = deps;
    for (const file of asStringList(raw.files_changed)) {
      if (!cur.filesChanged.includes(file)) cur.filesChanged.push(file);
    }
    if (typeof raw.question === "string" && raw.question) cur.question = raw.question;
    if (typeof raw.answer === "string" && raw.answer) cur.answer = raw.answer;
    if (typeof raw.summary === "string" && raw.summary) cur.summary = raw.summary;
    if (typeof raw.error === "string" && raw.error) cur.error = raw.error;
  };

  for (const item of items) {
    const data = item.data;
    if (!data || typeof data !== "object") continue;
    const sub = data.subagent;
    if (sub && typeof sub === "object" && !Array.isArray(sub)) {
      upsert(sub as Record<string, unknown>);
      if (item.kind === "file_change" && typeof data.file_path === "string" && data.file_path) {
        const sid = typeof (sub as Record<string, unknown>).id === "string" ? String((sub as Record<string, unknown>).id) : "";
        const existing = sid ? byId.get(sid) : undefined;
        if (existing && !existing.filesChanged.includes(data.file_path)) {
          existing.filesChanged.push(data.file_path);
        }
      }
    }
    const batch = data.subagent_batch;
    if (batch && typeof batch === "object" && !Array.isArray(batch)) {
      const results = (batch as Record<string, unknown>).results;
      if (Array.isArray(results)) {
        for (const entry of results) {
          if (entry && typeof entry === "object" && !Array.isArray(entry)) {
            upsert(entry as Record<string, unknown>);
          }
        }
      }
    }
  }
  return order.map((id) => byId.get(id)!);
}

/** Every row shown under the progress line counts, so the number matches what people see. */
function isCounted(step: WorkStep): boolean {
  return step.kind === "action" || step.kind === "files" || step.kind === "thinking";
}
/** A short warning for commands that delete or discard work; null for everything else. */
export function destructiveCommandWarning(command: string): string | null {
  const trimmed = command.trim();
  if (/^(echo|printf|grep|rg|ag|git\s+grep)\b/i.test(trimmed)) return null;
  if (/(^|[\s;&|])rm\s+((-[a-z]*[rf])|--(recursive|force)\b)/i.test(trimmed)) return "Deletes files";
  if (/(^|[\s;&|])(del|erase|rd|rmdir|remove-item)\s+/i.test(trimmed)) return "Deletes files";
  if (/\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f|push\s+(-f|--force)\b|branch\s+-D\b)/i.test(trimmed)) return "Can't be undone";
  if (/\bdrop\s+(table|database)\b/i.test(trimmed)) return "Deletes data";
  return null;
}

/** How long an action took, from its call to its result; null when either is missing. */
export function stepDurationMs(step: Pick<WorkStep, "items">): number | null {
  const call = step.items.find((item) => item.kind === "tool_call");
  const result = step.items.find((item) => item.kind === "tool_result");
  if (!call || !result) return null;
  const ms = Date.parse(result.created_at) - Date.parse(call.created_at);
  return Number.isFinite(ms) && ms >= 0 ? ms : null;
}

/** From the first step to the last result in a turn; null while nothing has finished. */
export function turnElapsedMs(turn: Pick<WorkTurn, "steps">): number | null {
  const times = turn.steps.flatMap((step) => step.items.map((item) => Date.parse(item.created_at))).filter(Number.isFinite);
  if (times.length < 2) return null;
  const ms = Math.max(...times) - Math.min(...times);
  return ms > 0 ? ms : null;
}

/** "0.4s", "4.2s", "1m 05s". */
export function formatStepDuration(ms: number): string {
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)}s`;
  const minutes = Math.floor(ms / 60_000);
  const seconds = Math.round((ms % 60_000) / 1000);
  return `${minutes}m ${String(seconds).padStart(2, "0")}s`;
}

/** The exit code a command reported, when the coding tool sent one. */
export function stepExitCode(step: Pick<WorkStep, "items">): number | null {
  const result = step.items.find((item) => item.kind === "tool_result");
  const code = result?.data?.exit_code;
  return typeof code === "number" ? code : null;
}

function buildSteps(items: WorkActivityItem[]): WorkStep[] {
  const steps: WorkStep[] = [];
  const byCallId = new Map<string, WorkStep>();
  const step = (kind: WorkStepKind, item: WorkActivityItem): WorkStep => {
    const next: WorkStep = { id: item.id, kind, summary: "", detail: "", items: [item], failed: false };
    steps.push(next);
    return next;
  };
  for (const item of items) {
    const callId = typeof item.data?.call_id === "string" ? item.data.call_id : "";
    const toolName = String(item.data?.tool_name ?? "");
    if (item.kind === "tool_call") {
      const added = step("action", item);
      added.summary = describeToolStep(toolName, toolArguments(item.data));
      added.detail = toolStepDetail(toolName, toolArguments(item.data));
      added.action = classifyTool(toolName, toolArguments(item.data));
      if (callId) byCallId.set(callId, added);
    } else if (item.kind === "tool_result") {
      const owner =
        (callId && byCallId.get(callId)) ||
        (!callId
          ? steps.slice().reverse().find(
              (s) =>
                s.kind === "action" &&
                s.items[0].kind === "tool_call" &&
                String(s.items[0].data?.tool_name ?? "") === toolName &&
                !s.items.some((i) => i.kind === "tool_result"),
            )
          : undefined);
      const target = owner || step("action", item);
      if (owner) target.items.push(item);
      else {
        target.summary = describeToolStep(toolName, toolArguments(item.data));
        target.detail = toolStepDetail(toolName, toolArguments(item.data));
        target.action = classifyTool(toolName, toolArguments(item.data));
      }
      if (item.data?.is_error) target.failed = true;
    } else if (item.kind === "file_change") {
      const prev = steps[steps.length - 1];
      const path = String(item.data?.file_path ?? "");
      const prevCall = prev?.kind === "action" ? prev.items[0] : null;
      if (prevCall && path && toolFilePath(toolArguments(prevCall.data)) === path) {
        prev.items.push(item);
      } else if (prev?.kind === "files") {
        prev.items.push(item);
      } else {
        step("files", item);
      }
    } else if (item.kind === "reasoning") {
      step("thinking", item);
    } else if (item.kind === "assistant_message") {
      step("message", item);
    } else if (
      item.kind === "status" &&
      (item.data?.subagent ||
        /^(?:Queued|Started|Completed|Cancelled|Answered|Resumed|Sent steering message to running)\b.*\bsubagent\b/i.test(
          item.text,
        ))
    ) {
      // Rendered in the dedicated clickable helpers list instead of raw status lines.
      continue;
    } else {
      step("note", item);
    }
  }
  for (const s of steps) {
    if (s.kind !== "files") continue;
    s.summary = describeFileChanges(s.items);
  }
  return steps;
}

function finishTurn(turn: WorkTurn, items: WorkActivityItem[]): WorkTurn {
  const problems = items.filter((item) => item.kind === "error");
  const rest = items.filter((item) => item.kind !== "error");
  let replyStart = rest.length;
  while (replyStart > 0 && rest[replyStart - 1].kind === "assistant_message") replyStart--;
  const steps = buildSteps(rest.slice(0, replyStart));
  const subagents = extractTurnSubagents(items);
  return {
    ...turn,
    steps,
    stepCount: steps.filter(isCounted).length,
    subagents,
    replies: rest.slice(replyStart),
    problems,
  };
}

/**
 * Group the feed into turns: the request, its live updates, one list of steps, the closing
 * reply, and any problems. Expects rows already passed through `coalesceWorkActivity`.
 */
export function groupWorkTurns(items: WorkActivityItem[]): WorkTurn[] {
  const turns: { turn: WorkTurn; items: WorkActivityItem[] }[] = [];
  const byRun = new Map<string, { turn: WorkTurn; items: WorkActivityItem[] }>();
  const open = (first: WorkActivityItem, prompt: WorkActivityItem | null) => {
    const entry = {
      turn: {
        id: first.id,
        runId: first.run_id ?? null,
        prompt,
        updates: [],
        steps: [],
        stepCount: 0,
        subagents: [],
        replies: [],
        problems: [],
      } as WorkTurn,
      items: [] as WorkActivityItem[],
    };
    turns.push(entry);
    if (first.run_id) byRun.set(first.run_id, entry);
    return entry;
  };
  for (const item of items) {
    const last = turns[turns.length - 1];
    if (item.kind === "user_message") {
      if (item.data?.mode === "steer" && last) {
        last.turn.updates.push(item);
        if (item.run_id && !byRun.has(item.run_id)) byRun.set(item.run_id, last);
      } else {
        open(item, item);
      }
      continue;
    }
    const entry = item.run_id
      ? (byRun.get(item.run_id) ?? open(item, null))
      : (last ?? open(item, null));
    entry.items.push(item);
  }
  return turns.map(({ turn, items: turnItems }) => finishTurn(turn, turnItems));
}

/** The progress line: "Working… · 3 steps" while running, then "Finished · 3 steps". */
export function progressLabel(status: WorkRunStatus, stepCount: number): string {
  if (status === "preparing" || status === "queued" || status === "running") {
    return stepCount > 0 ? `Working… · ${stepCountLabel(stepCount)}` : "Working…";
  }
  // "Finished" describes this turn; marking the whole task done is a separate choice.
  const word =
    status === "idle" || status === "completed" ? "Run finished" : status === "waiting" ? "Waiting for you" : workStatusLabel(status);
  return stepCount > 0 ? `${word} · ${stepCountLabel(stepCount)}` : word;
}

/** The line above the message box while a task runs; null when nothing is running. */
export function workProgressStatus(status: WorkRunStatus): string | null {
  if (status === "queued") return "Waiting to start…";
  if (status === "preparing" || status === "running") return "Working…";
  return null;
}

/** The status pill tone for a task or routine run. */
export function runStatusTone(status: WorkRunStatus): StatusTone {
  switch (status) {
    case "preparing":
    case "queued":
    case "running":
      return "busy";
    case "waiting":
      return "warn";
    case "completed":
    case "idle":
      return "ok";
    case "failed":
      return "problem";
    default:
      return "muted";
  }
}

export function workStatusLabel(status: WorkRunStatus): string {
  switch (status) {
    case "preparing":
      return "Preparing";
    case "queued":
      return "Waiting to start";
    case "running":
      return "Working";
    case "waiting":
      return "Needs input";
    case "completed":
      return "Finished";
    case "failed":
      return "Failed";
    case "interrupted":
    case "cancelled":
      return "Stopped";
    default:
      // The coding tool finished its turn; the task stays open until it's marked done.
      return "Ready for review";
  }
}

/** What a coding tool needs next, which picks its status and its one button. */
export type HarnessStatusKind =
  | "ready"
  | "sign_in"
  | "signing_in"
  | "failed"
  | "missing"
  | "model_needed"
  | "getting_ready"
  | "offline";

export interface HarnessStatus {
  kind: HarnessStatusKind;
  label: string;
  tone: StatusTone;
}

function isSigningIn(auth: WorkHarnessAuth): boolean {
  return auth.status === "starting" || auth.status === "waiting" || auth.status === "verifying";
}

/** The one status a coding tool shows, worded as what to do next. */
export function harnessStatus(auth: WorkHarnessAuth, installed: boolean): HarnessStatus {
  if (auth.login_method === "local") {
    if (auth.status === "not_connected") return { kind: "offline", label: "Not connected", tone: "muted" };
    if (!installed) return { kind: "offline", label: "Can't connect to Kadan", tone: "problem" };
    if (auth.status === "ready") return { kind: "ready", label: "Ready", tone: "ok" };
    if (isSigningIn(auth)) return { kind: "getting_ready", label: "Downloading AI model…", tone: "busy" };
    if (auth.status === "error") return { kind: "failed", label: "Couldn't get ready", tone: "problem" };
    return { kind: "model_needed", label: "AI model needed", tone: "warn" };
  }
  if (!installed || auth.status === "unavailable") {
    return { kind: "missing", label: "Not installed", tone: "muted" };
  }
  if (auth.status === "ready") return { kind: "ready", label: "Ready", tone: "ok" };
  if (isSigningIn(auth)) return { kind: "signing_in", label: "Signing in…", tone: "busy" };
  if (auth.status === "error") return { kind: "failed", label: "Couldn't sign in", tone: "problem" };
  return { kind: "sign_in", label: "Sign in needed", tone: "warn" };
}

export function harnessAuthLabel(auth: WorkHarnessAuth, installed: boolean): string {
  return harnessStatus(auth, installed).label;
}

export function encodeModelSelection(harnessId: string, modelId: string | null): string {
  return `${harnessId}::${modelId ?? ""}`;
}

export function decodeModelSelection(value: string): { harness: string; model: string | null } {
  const sep = value.indexOf("::");
  if (sep < 0) return { harness: value, model: null };
  const harness = value.slice(0, sep);
  const model = value.slice(sep + 2) || null;
  return { harness, model };
}

function localDateValue(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function sameDay(a: Date, b: Date): boolean {
  return localDateValue(a) === localDateValue(b);
}

/** Tomorrow at 9:00 AM local time. */
export function tomorrowMorning(now = new Date()): Date {
  const next = new Date(now);
  next.setDate(next.getDate() + 1);
  next.setHours(9, 0, 0, 0);
  return next;
}

/** The quick choices under Move to Later. */
export type LaterPreset =
  | { label: string; snooze_minutes: number }
  | { label: string; snoozed_until: string };

export function laterPresets(now = new Date()): LaterPreset[] {
  return [
    { label: "In 30 minutes", snooze_minutes: 30 },
    { label: "In 2 hours", snooze_minutes: 120 },
    { label: "Tomorrow morning", snoozed_until: tomorrowMorning(now).toISOString() },
  ];
}

/** Starting values for Pick a time: tomorrow at 9:00 AM, as date and time field values. */
export function defaultPickedTime(now = new Date()): { date: string; time: string } {
  return { date: localDateValue(tomorrowMorning(now)), time: "09:00" };
}

/** The ISO time for a picked date and time, or null when it is missing, invalid or not in the future. */
export function pickedTimeIso(date: string, time: string, now = new Date()): string | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !/^\d{2}:\d{2}$/.test(time)) return null;
  const picked = new Date(`${date}T${time}`);
  if (Number.isNaN(picked.getTime()) || picked.getTime() <= now.getTime()) return null;
  return picked.toISOString();
}

/** The header label for a task moved to Later: "Later until 4:30 PM", "Later until 9:00 AM tomorrow". */
export function laterUntilLabel(iso: string | null, now = new Date()): string {
  if (!iso) return "Later";
  const target = new Date(iso);
  if (Number.isNaN(target.getTime()) || target.getTime() <= now.getTime()) return "Later";
  const time = target.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  if (sameDay(target, now)) return `Later until ${time}`;
  const tomorrow = new Date(now);
  tomorrow.setDate(tomorrow.getDate() + 1);
  if (sameDay(target, tomorrow)) return `Later until ${time} tomorrow`;
  return `Later until ${target.toLocaleDateString(undefined, { month: "short", day: "numeric" })}`;
}

/** "On {computer}" for the Work composer, shown only when more than one computer is set up. */
export function runsOnLabel(
  machines: WorkMachine[],
  harness: WorkHarness | null | undefined,
  targetMachineName: string | null | undefined,
): string | null {
  if (machines.length < 2 || !harness) return null;
  if (harness.auth.login_method === "local") {
    // Local coding tools run where Kadan itself runs.
    const host = machines.find((m) => m.role === "host");
    return `On ${host?.display_name || "this computer"}`;
  }
  return `On ${targetMachineName || "this computer"}`;
}

/** Remaining snooze time such as "45m", "2h" or "3d"; null once it is due. */
export function snoozeRemaining(iso: string | null, now = Date.now()): string | null {
  if (!iso) return null;
  const target = new Date(iso).getTime();
  if (Number.isNaN(target)) return null;
  const mins = Math.ceil((target - now) / 60000);
  if (mins <= 0) return null;
  if (mins < 60) return `${mins}m`;
  const hrs = Math.round(mins / 60);
  if (hrs < 24) return `${hrs}h`;
  return `${Math.round(hrs / 24)}d`;
}

/** Compact sidebar timestamp: "now", "5m", "3h", "2d", "4w", then a date. */
export function relativeTime(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "";
  const mins = Math.floor((now - then) / 60000);
  if (mins < 1) return "now";
  if (mins < 60) return `${mins}m`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h`;
  const days = Math.floor(hrs / 24);
  if (days < 7) return `${days}d`;
  if (days < 35) return `${Math.floor(days / 7)}w`;
  return new Date(then).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/** Two-letter project badge, e.g. "Kadan" → "KA", "my-app" → "MA". */
export function projectInitials(title: string): string {
  const words = title.split(/[^\p{L}\p{N}]+/u).filter(Boolean);
  if (words.length >= 2) return (words[0][0] + words[1][0]).toUpperCase();
  return (words[0] ?? title).slice(0, 2).toUpperCase() || "?";
}

export function projectHue(id: string): number {
  let hash = 0;
  for (let i = 0; i < id.length; i++) hash = (hash * 31 + id.charCodeAt(i)) >>> 0;
  return hash % 360;
}

export function harnessMachineStatus(
  harness: WorkHarness,
): { label: string; tone: "ok" | "warn" | "muted" } {
  const local =
    harness.auth.login_method === "local" ||
    harness.id === "kadan" ||
    harness.id === "inkling";
  const status = harnessStatus(local ? { ...harness.auth, login_method: "local" } : harness.auth, harness.installed);
    if (status.kind === "offline") return { label: status.label, tone: "muted" };
  return { label: status.label, tone: status.tone === "ok" ? "ok" : "warn" };
}

/** "Codex on Work Laptop: Sign in needed." Uses the same status words as everywhere else. */
export function describeHarnessUnavailableOnMachine(
  harness: WorkHarness | null | undefined,
  machineName?: string | null,
): string | null {
  if (!harness || harness.auth.status === "ready") return null;
  const name =
    harness.display_name ||
    (harness.id === "kadan" || harness.id === "inkling" ? "Kadan" : "This coding tool");
  return `${name}${machineName ? ` on ${machineName}` : ""}: ${harnessMachineStatus(harness).label}.`;
}

export function formatMachineOs(os: WorkMachineOS): string {
  if (os === "windows") return "Windows";
  if (os === "macos") return "macOS";
  return "Linux";
}

export function matchesThreadQuery(
  thread: WorkThread,
  query: string,
  projectTitle = "",
  machineName = "",
): boolean {
  const needle = query.trim().toLowerCase();
  if (!needle) return true;
  const computer = (machineName || thread.machine_name || "").toLowerCase();
  return (
    thread.title.toLowerCase().includes(needle) ||
    thread.harness.toLowerCase().includes(needle) ||
    projectTitle.toLowerCase().includes(needle) ||
    computer.includes(needle)
  );
}

export function parseWorkHash(hash: string): string | null {
  const match = /^#work\/([0-9a-fA-F-]{8,64})$/.exec(hash.trim());
  return match ? match[1] : null;
}

/** Collapse duplicate Kadan / legacy Inkling entries (e.g. mixed-version servers) into one Kadan harness. */
export function dedupeLocalHarnesses(harnesses: WorkHarness[]): WorkHarness[] {
  const localIndices: number[] = [];
  for (let i = 0; i < harnesses.length; i++) {
    if (harnesses[i].id === "kadan" || harnesses[i].id === "inkling") {
      localIndices.push(i);
    }
  }
  if (localIndices.length <= 1) return harnesses;

  const locals = localIndices.map((idx) => harnesses[idx]);
  const primary =
    locals.find((h) => h.id === "kadan" && h.auth.status === "ready") ??
    locals.find((h) => h.id === "kadan") ??
    locals.find((h) => h.auth.status === "ready") ??
    locals[0];

  const mergedById = new Map<string, WorkHarnessModel>();
  const order: string[] = [];
  for (const h of [primary, ...locals.filter((x) => x !== primary)]) {
    for (const m of h.models ?? []) {
      if (!m?.id) continue;
      const existing = mergedById.get(m.id);
      if (!existing) {
        mergedById.set(m.id, m);
        order.push(m.id);
      } else if (existing.available === false && m.available !== false) {
        mergedById.set(m.id, { ...m, available: true, unavailable_reason: null });
      }
    }
  }
  const mergedModels = order
    .map((id) => mergedById.get(id)!)
    .sort((a, b) => Number(a.available === false) - Number(b.available === false));

  const readyAuth = locals.find((h) => h.auth.status === "ready")?.auth ?? primary.auth;
  const firstAvailable = mergedModels.find((m) => m.available !== false);
  const preferredDefault =
    primary.default_model &&
    mergedById.get(primary.default_model)?.available !== false
      ? primary.default_model
      : (firstAvailable?.id ?? mergedModels[0]?.id ?? null);
  const merged: WorkHarness = {
    ...primary,
    id: "kadan",
    display_name: "Kadan",
    installed: locals.some((h) => h.installed),
    auth: readyAuth,
    models: mergedModels,
    default_model: preferredDefault,
  };

  const firstIdx = localIndices[0];
  const out: WorkHarness[] = [];
  for (let i = 0; i < harnesses.length; i++) {
    if (i === firstIdx) {
      out.push(merged);
    } else if (harnesses[i].id !== "kadan" && harnesses[i].id !== "inkling") {
      out.push(harnesses[i]);
    }
  }
  return out;
}

export const listWorkMachines = () => api<WorkMachine[]>("/work/machines");
export const updateWorkMachine = (
  id: string,
  body: { display_name: string; expected_version: number },
) => api<WorkMachine>(`/work/machines/${encodeURIComponent(id)}`, body, "PUT");
export const deleteWorkMachine = (id: string) =>
  api<void>(`/work/machines/${encodeURIComponent(id)}`, undefined, "DELETE");
export const revokeWorkMachine = (id: string) =>
  api<{ revoked: number }>(`/work/machines/${encodeURIComponent(id)}/revoke`, {}, "POST");
export const listWorkMachineHarnesses = (machineId: string) =>
  api<WorkHarness[]>(`/work/machines/${encodeURIComponent(machineId)}/harnesses`).then(
    dedupeLocalHarnesses,
  );

export const listWorkProjects = (machineId?: string) =>
  api<WorkProject[]>(
    `/work/projects${machineId ? `?machine_id=${encodeURIComponent(machineId)}` : ""}`,
  );
export const createWorkProject = (body: {
  title?: string | null;
  root_path: string;
  machine_id?: string | null;
}) => api<WorkProject>("/work/projects", body, "POST");
export const updateWorkProject = (
  id: string,
  body: { title?: string; expected_version: number },
) => api<WorkProject>(`/work/projects/${encodeURIComponent(id)}`, body, "PUT");
export const deleteWorkProject = (id: string, force = false) =>
  api<void>(`/work/projects/${encodeURIComponent(id)}${force ? "?force=true" : ""}`, undefined, "DELETE");

export const browseWorkFilesystem = (path?: string, machineId?: string) => {
  const query = path ? `?path=${encodeURIComponent(path)}` : "";
  if (machineId) {
    return api<FilesystemBrowseResponse>(
      `/work/machines/${encodeURIComponent(machineId)}/filesystem/browse${query}`,
    );
  }
  return api<FilesystemBrowseResponse>(`/work/filesystem/browse${query}`);
};

export const listWorkHarnesses = (machineId?: string) =>
  machineId
    ? listWorkMachineHarnesses(machineId)
    : api<WorkHarness[]>("/work/harnesses").then(dedupeLocalHarnesses);
export const startHarnessSignIn = (harnessId: string) =>
  api<WorkHarnessAuth>(`/work/harnesses/${encodeURIComponent(harnessId)}/sign-in`, {}, "POST");
export const getHarnessSignIn = (harnessId: string) =>
  api<WorkHarnessAuth>(`/work/harnesses/${encodeURIComponent(harnessId)}/sign-in`);
export const submitHarnessSignIn = (
  harnessId: string,
  body: { code?: string; credential?: string; account_label?: string },
) => api<WorkHarnessAuth>(`/work/harnesses/${encodeURIComponent(harnessId)}/sign-in/submit`, body, "POST");
export const signOutHarness = (harnessId: string) =>
  api<WorkHarnessAuth>(`/work/harnesses/${encodeURIComponent(harnessId)}/sign-in`, undefined, "DELETE");

export const getWorkSettings = () => api<WorkSettings>("/work/settings");
export const updateWorkSettings = (body: WorkSettingsUpdate) =>
  api<WorkSettings>("/work/settings", body, "PUT");

export const listWorkThreads = () => api<WorkThread[]>("/work/threads");
export const createWorkThread = (body: {
  project_id: string;
  machine_id?: string | null;
  title?: string | null;
  harness: string;
  model?: string | null;
  model_options?: Record<string, unknown>;
  prompt?: string | null;
  images?: string[];
}) => api<WorkThread>("/work/threads", body, "POST");
export const getWorkThreadDetail = (id: string) =>
  api<WorkThreadDetail>(`/work/threads/${encodeURIComponent(id)}`);
export const listWorkActivity = (
  id: string,
  params?: { after_position?: number; before_position?: number; tail?: boolean; limit?: number },
) => {
  const query = new URLSearchParams();
  if (params?.after_position !== undefined) query.set("after_position", String(params.after_position));
  if (params?.before_position !== undefined) query.set("before_position", String(params.before_position));
  if (params?.tail) query.set("tail", "true");
  if (params?.limit !== undefined) query.set("limit", String(params.limit));
  const suffix = query.toString() ? `?${query.toString()}` : "";
  return api<WorkActivityItem[]>(`/work/threads/${encodeURIComponent(id)}/activity${suffix}`);
};
export const updateWorkThread = (
  id: string,
  body: {
    title?: string;
    harness?: string;
    model?: string | null;
    model_options?: Record<string, unknown>;
    expected_version: number;
  },
) => api<WorkThread>(`/work/threads/${encodeURIComponent(id)}`, body, "PUT");
export const deleteWorkThread = (id: string) =>
  api<void>(`/work/threads/${encodeURIComponent(id)}`, undefined, "DELETE");
export const organizeWorkThread = (
  id: string,
  body: { action: "default" | "snooze" | "settle" | "unsettle"; snooze_minutes?: number; snoozed_until?: string },
) => api<WorkThread>(`/work/threads/${encodeURIComponent(id)}/organize`, body, "POST");
export const sendWorkMessage = (
  id: string,
  body: { prompt: string; mode: "send" | "steer" | "queue"; images?: string[] },
) => api<WorkRun>(`/work/threads/${encodeURIComponent(id)}/runs`, body, "POST");
export const interruptWorkThread = (id: string) =>
  api<WorkThread>(`/work/threads/${encodeURIComponent(id)}/interrupt`, {}, "POST");
export const respondWorkPendingRequest = (
  threadId: string,
  requestId: string,
  response: Record<string, unknown>,
) =>
  api<WorkThread>(
    `/work/threads/${encodeURIComponent(threadId)}/pending-requests/${encodeURIComponent(requestId)}/respond`,
    { response },
    "POST",
  );
