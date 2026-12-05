import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlarmClock,
  ArrowLeft,
  Bot,
  Brain,
  ChevronRight,
  Ellipsis,
  FileCode2,
  Folder,
  FolderPlus,
  Monitor,
  Shield,
  ShieldOff,
  Terminal,
  X,
} from "lucide-react";
import ConfirmDialog from "./ConfirmDialog";
import FolderPickerDialog from "./FolderPickerDialog";
import Markdown from "./Markdown";
import ModelPicker from "./ModelPicker";
import { retryable, SOMETHING_WENT_WRONG } from "./problem";
import ProblemMessage, { ProblemDetails } from "./ProblemMessage";
import ProjectPicker from "./ProjectPicker";
import { Button, Loading, Notice, StatusPill } from "./ui";
import ChatComposer, { useUndoDiscard } from "./ChatComposer";
import type { SettingsSectionId } from "./settings/sections";
import { usePopover } from "./popover";
import { getDesktopWorkComputer, isDesktopApp, pickDesktopFolder } from "./desktop";
import {
  approvalQuestion,
  coalesceWorkActivity,
  createWorkProject,
  createWorkThread,
  decodeModelSelection,
  deleteWorkThread,
  describeHarnessUnavailableOnMachine,
  encodeModelSelection,
  defaultPickedTime,
  extractContextUsage,
  getWorkSettings,
  getWorkThreadDetail,
  groupWorkTurns,
  interruptWorkThread,
  isContextNearlyFull,
  isThreadActive,
  laterPresets,
  laterUntilLabel,
  listWorkActivity,
  listWorkHarnesses,
  listWorkMachines,
  listWorkProjects,
  mergeWorkActivity,
  organizeWorkThread,
  pendingRequestsFor,
  permissionModeOf,
  pickedTimeIso,
  progressLabel,
  reasoningPreview,
  respondWorkPendingRequest,
  runsOnLabel,
  sendWorkMessage,
  updateWorkThread,
  runStatusTone,
  workProgressStatus,
  workStatusLabel,
  type SubagentSnapshot,
  type WorkActivityItem,
  type WorkHarness,
  type WorkMachine,
  type WorkPendingRequest,
  type WorkPermissionMode,
  type WorkProject,
  type WorkRunStatus,
  type WorkStep,
  type WorkThreadDetail,
  type WorkTurn,
} from "./work";

const LAST_PROJECT_KEY = "kadan:work:lastProjectId";
const LAST_MODEL_KEY = "kadan:work:lastModel";
const LAST_OPTIONS_KEY = "kadan:work:lastModelOptions";

/** A Work message that failed to send, kept for Try again and Edit. */
interface UnsentWorkMessage {
  text: string;
  images: { name: string; dataUrl: string }[];
  mode: "send" | "steer" | "queue";
}

interface Props {
  threadId: string | null;
  newThreadHeader?: React.ReactNode;
  serverConnectionState?: string;
  agentName?: string;
  participantNames?: Record<string, string>;
  onThreadCreated?: (threadId: string) => void;
  /** Opens one Settings section: Coding tools for tool problems, Computers & folders for folders. */
  onOpenSettings?: (section: SettingsSectionId) => void;
  /** Opens the new-task screen. */
  onStartNew?: () => void;
  onChanged: () => void;
  onDeleted: () => void;
}

function readStorage(key: string): string {
  try {
    return typeof localStorage !== "undefined" ? (localStorage.getItem(key) ?? "") : "";
  } catch {
    return "";
  }
}

function writeStorage(key: string, value: string): void {
  try {
    if (typeof localStorage !== "undefined" && value) {
      localStorage.setItem(key, value);
    }
  } catch {
    // Ignore storage errors.
  }
}

function readOptions(): Record<string, unknown> {
  try {
    const parsed = JSON.parse(readStorage(LAST_OPTIONS_KEY) || "{}");
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const next = { ...(parsed as Record<string, unknown>) };
    delete next.permission_mode;
    return next;
  } catch {
    return {};
  }
}

function writeModelOptions(options: Record<string, unknown>): void {
  const next = { ...options };
  delete next.permission_mode;
  writeStorage(LAST_OPTIONS_KEY, JSON.stringify(next));
}

function pickInitialModel(harnesses: WorkHarness[]): string {
  const firstAvailableModel = (h: WorkHarness): string | null => {
    const defaultEntry = h.default_model
      ? h.models.find((m) => m.id === h.default_model && m.available !== false)
      : undefined;
    if (defaultEntry) return defaultEntry.id;
    const avail = h.models.find((m) => m.available !== false);
    return avail?.id ?? h.default_model ?? h.models[0]?.id ?? null;
  };
  const saved = readStorage(LAST_MODEL_KEY);
  if (saved) {
    const { harness, model } = decodeModelSelection(saved);
    const match = harnesses.find(
      (h) =>
        (h.id === harness || (harness === "inkling" && h.id === "kadan")) &&
        h.auth.status === "ready",
    );
    if (match) {
      const validModel =
        model && match.models.some((m) => m.id === model && m.available !== false)
          ? model
          : firstAvailableModel(match);
      return encodeModelSelection(match.id, validModel);
    }
  }
  const preferred = harnesses.find((h) => h.auth.status === "ready") ?? harnesses[0];
  if (!preferred) return "";
  return encodeModelSelection(preferred.id, firstAvailableModel(preferred));
}

function PendingCard({
  request,
  codingTool,
  busy,
  onRespond,
}: {
  request: WorkPendingRequest;
  codingTool: string | null;
  busy: boolean;
  onRespond: (requestId: string, response: Record<string, unknown>) => Promise<void>;
}) {
  const [answer, setAnswer] = useState("");
  const isApproval = request.kind === "approval";
  const technical = [
    request.title && `${request.title}`,
    request.tool_name && `Tool: ${request.tool_name}`,
    request.arguments && Object.keys(request.arguments).length > 0
      ? JSON.stringify(request.arguments, null, 2)
      : "",
  ].filter(Boolean).join("\n");

  return (
    <section
      className={`work-pending-card ${isApproval ? "is-approval" : "is-question"}`}
      aria-live="polite"
    >
      <strong className="work-pending-head">
        {isApproval
          ? approvalQuestion(request, codingTool)
          : `${codingTool || "Your coding tool"} has a question.`}
      </strong>
      {request.prompt && <p className="work-pending-prompt">{request.prompt}</p>}
      {isApproval ? (
        <div className="work-pending-actions">
          <Button
            variant="primary"
            disabled={busy}
            onClick={() => void onRespond(request.id, { decision: "approve" })}
          >
            Allow once
          </Button>
          <Button
            disabled={busy}
            onClick={() => void onRespond(request.id, { decision: "approve_session" })}
          >
            Allow for this task
          </Button>
          <Button
            disabled={busy}
            onClick={() => void onRespond(request.id, { decision: "deny" })}
          >
            Don't allow
          </Button>
        </div>
      ) : (
        <div className="work-pending-question-body">
          {request.options.length > 0 && (
            <div className="work-pending-options">
              {request.options.map((opt, idx) => {
                const label = String(opt.label ?? opt.name ?? opt.value ?? `Option ${idx + 1}`);
                const value = String(opt.value ?? opt.label ?? label);
                return (
                  <Button
                    key={`${request.id}-opt-${idx}`}
                    disabled={busy}
                    onClick={() => void onRespond(request.id, { answer: value })}
                  >
                    {label}
                  </Button>
                );
              })}
            </div>
          )}
          <form
            className="work-pending-form"
            onSubmit={(event) => {
              event.preventDefault();
              if (!answer.trim()) return;
              void onRespond(request.id, { answer: answer.trim() }).then(() => setAnswer(""));
            }}
          >
            <input
              type="text"
              value={answer}
              aria-label="Your answer"
              onChange={(event) => setAnswer(event.target.value)}
              placeholder="Type your answer…"
              disabled={busy}
            />
            <Button type="submit" variant="primary" disabled={busy || !answer.trim()}>
              Send answer
            </Button>
          </form>
        </div>
      )}
      <ProblemDetails detail={technical} />
    </section>
  );
}

function UserMessage({ item }: { item: WorkActivityItem }) {
  const steered = item.data?.mode === "steer";
  const imageCount = Number(item.data?.image_count ?? 0);
  return (
    <article className="work-item work-item-user">
      <div className="work-user-bubble">{item.text}</div>
      {(steered || imageCount > 0) && (
        <div className="work-item-meta">
          {steered && <span>Sent while the task was running</span>}
          {imageCount > 0 && (
            <StatusPill>
              {imageCount} {imageCount === 1 ? "image" : "images"}
            </StatusPill>
          )}
        </div>
      )}
    </article>
  );
}

function ReasoningRow({ item, live }: { item: WorkActivityItem; live: boolean }) {
  const preview = reasoningPreview(item.text);
  return (
    <details className={`work-item-step work-item-reasoning ${live ? "is-live" : ""}`}>
      <summary>
        <Brain size={13} aria-hidden="true" />
        <span className="work-step-label">
          {live ? "Thinking…" : "Thinking"}
          {preview && <span className="work-step-preview"> — {preview}</span>}
        </span>
        <ChevronRight size={13} className="work-step-chevron" aria-hidden="true" />
      </summary>
      <p>{item.text}</p>
    </details>
  );
}

function commandText(args: Record<string, unknown>): string {
  const command = args.command;
  if (Array.isArray(command)) return command.map(String).join(" ");
  return typeof command === "string" ? command : "";
}

/** The technical record of one step: tool name, input, changed files and output. */
function StepDetails({ step }: { step: WorkStep }) {
  return (
    <div className="work-step-details">
      {step.items.map((item) => {
        if (item.kind === "tool_call") {
          const args =
            item.data?.arguments && typeof item.data.arguments === "object"
              ? (item.data.arguments as Record<string, unknown>)
              : {};
          const command = commandText(args);
          const input = command
            ? `$ ${command}`
            : Object.keys(args).length > 0
              ? JSON.stringify(args, null, 2)
              : item.text;
          return (
            <div key={item.id} className="work-step-record">
              <code className="work-step-tool">{String(item.data?.tool_name ?? "tool")}</code>
              {input && <pre className="work-code-block">{input}</pre>}
            </div>
          );
        }
        if (item.kind === "tool_result") {
          return item.text ? (
            <pre key={item.id} className="work-code-block">{item.text}</pre>
          ) : null;
        }
        if (item.kind === "file_change") {
          const changeType = String(item.data?.change_type ?? "modified");
          return (
            <div key={item.id} className="work-step-record">
              <div className="work-step-file">
                <FileCode2 size={13} aria-hidden="true" />
                <span className="work-file-path">{String(item.data?.file_path ?? "")}</span>
                <span className="work-step-change">{changeType}</span>
              </div>
              {item.text && <pre className="work-code-block">{item.text}</pre>}
            </div>
          );
        }
        return null;
      })}
    </div>
  );
}

function StepRow({ step, live }: { step: WorkStep; live: boolean }) {
  const first = step.items[0];
  if (step.kind === "thinking") return <ReasoningRow item={first} live={live} />;
  if (step.kind === "message") {
    return (
      <div className="work-step-message">
        <Markdown>{first.text}</Markdown>
      </div>
    );
  }
  if (step.kind === "note") {
    return (
      <p className="work-step-note">
        {first.kind === "pending_request" ? `Asked you: ${first.text}` : first.text}
      </p>
    );
  }
  const Icon = step.kind === "files" ? FileCode2 : Terminal;
  return (
    <details className={`work-item-step work-item-tool ${step.failed ? "is-error" : ""}`}>
      <summary>
        <Icon size={13} aria-hidden="true" />
        <span className="work-step-label">{step.summary}</span>
        {step.failed && <StatusPill tone="problem">Failed</StatusPill>}
        <ChevronRight size={13} className="work-step-chevron" aria-hidden="true" />
      </summary>
      <StepDetails step={step} />
    </details>
  );
}

function subagentRoleLabel(role: string): string {
  switch (role) {
    case "researcher":
      return "Research";
    case "reviewer":
      return "Review";
    case "lead":
      return "Lead";
    default:
      return "Coding";
  }
}

function subagentStatusDisplay(
  status: SubagentSnapshot["status"],
): { label: string; tone: "ok" | "busy" | "warn" | "problem" | "muted" } {
  switch (status) {
    case "running":
      return { label: "Working", tone: "busy" };
    case "waiting_for_parent":
      return { label: "Asked coordinator", tone: "warn" };
    case "completed":
      return { label: "Done", tone: "ok" };
    case "failed":
      return { label: "Failed", tone: "problem" };
    case "cancelled":
      return { label: "Stopped", tone: "muted" };
    default:
      return { label: "Waiting", tone: "muted" };
  }
}

function subagentModelLabel(modelId: string | null): string | null {
  if (!modelId) return null;
  if (modelId.startsWith("qwen4-")) {
    if (modelId.includes("-q2-")) return "Qwen 4 35B (Compact)";
    if (modelId.includes("-q8-")) return "Qwen 4 35B (Higher quality)";
    return "Qwen 4 35B";
  }
  if (modelId.startsWith("inkling-")) {
    return modelId.includes("q8-0") ? "Inkling 2 Mini (Q8)" : "Inkling 2 Mini";
  }
  return modelId;
}

function SubagentCards({ subagents, live }: { subagents: SubagentSnapshot[]; live: boolean }) {
  const activeCount = subagents.filter(
    (s) => s.status === "running" || s.status === "queued" || s.status === "waiting_for_parent",
  ).length;
  const heading =
    activeCount > 0
      ? `Helpers · ${activeCount} active of ${subagents.length}`
      : `Helpers · ${subagents.length} ${subagents.length === 1 ? "helper" : "helpers"}`;
  return (
    <details className={`work-subagents ${live ? "is-live" : ""}`} open={activeCount > 0}>
      <summary>
        <span className="work-step-label">{heading}</span>
        <ChevronRight size={13} className="work-step-chevron" aria-hidden="true" />
      </summary>
      <div className="work-subagents-list">
        {subagents.map((sub) => {
          const badge = subagentStatusDisplay(sub.status);
          const indent = Math.min(3, Math.max(0, sub.depth - 1));
          return (
            <details
              key={sub.id}
              className="work-subagent-card"
              style={{ marginLeft: indent * 16 }}
              open={sub.status === "waiting_for_parent" || sub.status === "failed"}
            >
              <summary>
                <span className="work-subagent-name">{sub.id}</span>
                <span className="work-subagent-role">{subagentRoleLabel(sub.role)}</span>
                {sub.model && (
                  <span className="work-subagent-wave">{subagentModelLabel(sub.model)}</span>
                )}
                {sub.wave > 0 && <span className="work-subagent-wave">Wave {sub.wave + 1}</span>}
                <StatusPill tone={badge.tone}>{badge.label}</StatusPill>
                <ChevronRight size={13} className="work-step-chevron" aria-hidden="true" />
              </summary>
              <div className="work-subagent-body">
                {sub.ownedPaths.length > 0 && (
                  <div className="work-subagent-meta">
                    Scope: <code>{sub.ownedPaths.join(", ")}</code>
                  </div>
                )}
                {sub.dependsOn.length > 0 && (
                  <div className="work-subagent-meta">
                    After: <code>{sub.dependsOn.join(", ")}</code>
                  </div>
                )}
                {sub.filesChanged.length > 0 && (
                  <div className="work-subagent-meta">
                    Changed: <code>{sub.filesChanged.join(", ")}</code>
                  </div>
                )}
                {sub.question && (
                  <div className="work-subagent-qa">
                    <strong>Question:</strong> {sub.question}
                    {sub.answer && (
                      <div>
                        <strong>Answer:</strong> {sub.answer}
                      </div>
                    )}
                  </div>
                )}
                {sub.summary && <p className="work-subagent-summary">{sub.summary}</p>}
                {sub.error && <p className="work-subagent-error">{sub.error}</p>}
              </div>
            </details>
          );
        })}
      </div>
    </details>
  );
}

function TurnView({ turn, status }: { turn: WorkTurn; status: WorkRunStatus }) {
  const running = status === "preparing" || status === "queued" || status === "running";
  const lastStep = turn.steps[turn.steps.length - 1];
  return (
    <section className="work-turn">
      {turn.prompt && <UserMessage item={turn.prompt} />}
      {turn.updates.map((item) => (
        <UserMessage key={item.id} item={item} />
      ))}
      {turn.subagents.length > 0 && <SubagentCards subagents={turn.subagents} live={running} />}
      {turn.steps.length > 0 && (
        <details className={`work-progress ${running ? "is-live" : ""}`}>
          <summary>
            <span className="work-step-label">{progressLabel(status, turn.stepCount)}</span>
            <ChevronRight size={13} className="work-step-chevron" aria-hidden="true" />
          </summary>
          <div className="work-progress-steps">
            {turn.steps.map((step) => (
              <StepRow
                key={step.id}
                step={step}
                live={running && step === lastStep && step.kind === "thinking"}
              />
            ))}
          </div>
        </details>
      )}
      {turn.replies.map((item) => (
        <article key={item.id} className="work-item work-item-assistant">
          <Markdown>{item.text}</Markdown>
        </article>
      ))}
      {turn.problems.map((item) => (
        <ProblemMessage
          key={item.id}
          className="work-item"
          error={{ message: SOMETHING_WENT_WRONG, detail: item.text }}
        />
      ))}
    </section>
  );
}

export default function WorkThreadView({
  threadId,
  newThreadHeader,
  serverConnectionState,
  agentName,
  participantNames,
  onThreadCreated,
  onOpenSettings,
  onStartNew,
  onChanged,
  onDeleted,
}: Props) {
  const isNew = threadId === null;
  const [detail, setDetail] = useState<WorkThreadDetail | null>(null);
  const [harnesses, setHarnesses] = useState<WorkHarness[]>([]);
  const [projects, setProjects] = useState<WorkProject[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState("");
  const [selectedModelKey, setSelectedModelKey] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [draft, setDraft] = useState("");
  const [taskMenuOpen, setTaskMenuOpen] = useState(false);
  /** Pick a time's value as `YYYY-MM-DDTHH:MM`. */
  const [pickedTime, setPickedTime] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [attachedImages, setAttachedImages] = useState<{ name: string; dataUrl: string }[]>([]);
  const [folderDialogOpen, setFolderDialogOpen] = useState(false);
  const [selectedOptions, setSelectedOptions] = useState<Record<string, unknown>>(() => readOptions());
  const [defaultPermissionMode, setDefaultPermissionMode] =
    useState<WorkPermissionMode>("full_auto");
  const [earlierActivity, setEarlierActivity] = useState<WorkActivityItem[]>([]);
  const [loadingEarlier, setLoadingEarlier] = useState(false);
  const [machines, setMachines] = useState<WorkMachine[]>([]);
  const [folderDialogMachineId, setFolderDialogMachineId] = useState<string | undefined>(undefined);
  const [localDesktopMachineId, setLocalDesktopMachineId] = useState<string | null>(null);
  const [setupAttempt, setSetupAttempt] = useState(0);
  const [unsent, setUnsent] = useState<UnsentWorkMessage | null>(null);
  const discardedMessage = useUndoDiscard<UnsentWorkMessage>((message) =>
    setUnsent((current) => current ?? message),
  );
  const [taskMenuStep, setTaskMenuStep] = useState<"main" | "later" | "pick">("main");
  const feedEndRef = useRef<HTMLDivElement>(null);
  const taskMenuRef = useRef<HTMLDivElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);
  const closeTaskMenu = useCallback(() => setTaskMenuOpen(false), []);
  const taskMenuPlacement = usePopover(taskMenuOpen, closeTaskMenu, taskMenuRef, 260);

  const load = useCallback(
    async (showSpinner = false) => {
      if (!threadId) return;
      if (showSpinner) setLoading(true);
      try {
        const next = await getWorkThreadDetail(threadId);
        setDetail(next);
        setError("");
      } catch (err) {
        setError(retryable(err, () => void load(false)));
      } finally {
        if (showSpinner) setLoading(false);
      }
    },
    [threadId],
  );

  useEffect(() => {
    setEarlierActivity([]);
    if (isNew) {
      setDetail(null);
      setSelectedOptions((prev) => {
        if (!("permission_mode" in prev)) return prev;
        const next = { ...prev };
        delete next.permission_mode;
        return next;
      });
      setLoading(true);
      void Promise.all([
        listWorkProjects(),
        listWorkMachines().catch(() => [] as WorkMachine[]),
        getWorkSettings().catch(() => ({
          default_permission_mode: "full_auto" as WorkPermissionMode,
          updated_at: null,
        })),
        isDesktopApp() && typeof getDesktopWorkComputer === "function"
          ? getDesktopWorkComputer().catch(() => null)
          : Promise.resolve(null),
      ])
        .then(async ([projList, machineList, workSettings, localComp]) => {
          setProjects(projList);
          setMachines(machineList);
          setDefaultPermissionMode(workSettings.default_permission_mode);
          setLocalDesktopMachineId(localComp?.machine_id ?? null);
          const savedProject = readStorage(LAST_PROJECT_KEY);
          const firstOnlineProject = projList.find((p) => {
            if (!p.machine_id) return true;
            const m = machineList.find((item) => item.id === p.machine_id);
            return m ? m.online : p.machine_online !== false;
          });
          const initialProject =
            (savedProject && projList.some((p) => p.id === savedProject)
              ? savedProject
              : (firstOnlineProject?.id ?? projList[0]?.id)) ?? "";
          setSelectedProjectId((prev) =>
            prev && projList.some((p) => p.id === prev) ? prev : initialProject,
          );
          const chosenProj = projList.find((p) => p.id === initialProject) ?? null;
          const targetMachineId = chosenProj?.machine_id ?? undefined;
          let harnessList: WorkHarness[];
          try {
            harnessList = await listWorkHarnesses(targetMachineId);
          } catch {
            harnessList = targetMachineId ? await listWorkHarnesses() : [];
          }
          setHarnesses(harnessList);
          setSelectedModelKey((prev) => {
            if (!prev) return pickInitialModel(harnessList);
            const { harness, model } = decodeModelSelection(prev);
            const match = harnessList.find(
              (h) => h.id === harness || (harness === "inkling" && h.id === "kadan"),
            );
            if (!match) return pickInitialModel(harnessList);
            const selectedEntry = model ? match.models.find((m) => m.id === model) : null;
            if (selectedEntry && selectedEntry.available === false) {
              return pickInitialModel(harnessList);
            }
            return prev;
          });
          setError("");
        })
        .catch((err) => {
          setError(retryable(err, () => setSetupAttempt((n) => n + 1)));
        })
        .finally(() => setLoading(false));
      return;
    }

    void load(true);
    void listWorkMachines()
      .then(setMachines)
      .catch(() => {});
    void getWorkSettings()
      .then((workSettings) => setDefaultPermissionMode(workSettings.default_permission_mode))
      .catch(() => {});
  }, [isNew, load, setupAttempt]);

  // Reactively fetch per-computer harness snapshot whenever the selected computer changes,
  // keeping the currently chosen harness selected even if unavailable on the target computer.
  const selectedNewProject = isNew ? (projects.find((p) => p.id === selectedProjectId) ?? null) : null;
  const activeMachineId = isNew
    ? (selectedNewProject?.machine_id ?? null)
    : (detail?.thread.machine_id ?? detail?.project?.machine_id ?? null);

  const hasDetail = Boolean(detail);
  const prevConnectionStateRef = useRef(serverConnectionState);

  const applyHarnessList = useCallback(
    (list: WorkHarness[]) => {
      setHarnesses(list);
      if (isNew) {
        setSelectedModelKey((prev) => {
          if (!prev) return pickInitialModel(list);
          const { harness, model } = decodeModelSelection(prev);
          const match = list.find(
            (h) => h.id === harness || (harness === "inkling" && h.id === "kadan"),
          );
          if (!match) return pickInitialModel(list);
          const selectedEntry = model ? match.models.find((m) => m.id === model) : null;
          if (selectedEntry && selectedEntry.available === false) {
            return pickInitialModel(list);
          }
          return prev;
        });
      }
    },
    [isNew],
  );

  const refreshProjectsAndMachines = useCallback(async () => {
    try {
      const [projList, machineList] = await Promise.all([
        isNew ? listWorkProjects().catch(() => null) : Promise.resolve(null),
        listWorkMachines().catch(() => null),
      ]);
      if (machineList) setMachines(machineList);
      if (projList) {
        setProjects(projList);
        const firstOnline = projList.find((p) => {
          if (!p.machine_id) return true;
          const m = (machineList ?? []).find((item) => item.id === p.machine_id);
          return m ? m.online : p.machine_online !== false;
        });
        const fallbackProject = firstOnline?.id ?? projList[0]?.id ?? "";
        setSelectedProjectId((prev) =>
          prev && projList.some((p) => p.id === prev) ? prev : fallbackProject,
        );
      }
    } catch {
      // Best-effort refresh when switching between server and local offline mirror.
    }
  }, [isNew]);

  const refreshHarnesses = useCallback(async () => {
    let list: WorkHarness[];
    let fellBackToLocal = false;
    try {
      list = await listWorkHarnesses(activeMachineId ?? undefined);
    } catch {
      if (!activeMachineId) return;
      try {
        // Offline / server-unreachable fallback: load this computer's local harnesses
        // (local model selectable + cached server models greyed out as Offline).
        list = await listWorkHarnesses();
        fellBackToLocal = true;
      } catch {
        return;
      }
    }
    applyHarnessList(list);
    if (fellBackToLocal) {
      void refreshProjectsAndMachines();
    }
  }, [activeMachineId, applyHarnessList, refreshProjectsAndMachines]);

  useEffect(() => {
    if (prevConnectionStateRef.current === serverConnectionState) return;
    prevConnectionStateRef.current = serverConnectionState;
    if (isNew && loading) return;
    if (!isNew && !hasDetail) return;
    void (async () => {
      await refreshProjectsAndMachines();
      await refreshHarnesses();
    })();
  }, [serverConnectionState, isNew, loading, hasDetail, refreshProjectsAndMachines, refreshHarnesses]);

  useEffect(() => {
    if (isNew && loading) return;
    if (!isNew && !detail) return;
    let cancelled = false;
    const cachedMachine =
      activeMachineId && serverConnectionState !== "disconnected"
        ? machines.find((m) => m.id === activeMachineId)
        : null;
    if (cachedMachine && cachedMachine.harnesses.length > 0) {
      setHarnesses(cachedMachine.harnesses);
    }
    void (async () => {
      if (!cancelled) await refreshHarnesses();
    })();
    return () => {
      cancelled = true;
    };
  }, [activeMachineId, isNew, loading, hasDetail, serverConnectionState, refreshHarnesses]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onFocus = () => void refreshHarnesses();
    window.addEventListener("focus", onFocus);
    const timer = setInterval(() => void refreshHarnesses(), 15000);
    return () => {
      window.removeEventListener("focus", onFocus);
      clearInterval(timer);
    };
  }, [refreshHarnesses]);

  const active = detail ? isThreadActive(detail.thread.run_status) : false;

  useEffect(() => {
    if (isNew) return;
    const intervalMs = active ? 700 : 6000;
    const timer = setInterval(() => void load(false), intervalMs);
    return () => clearInterval(timer);
  }, [isNew, active, load]);

  const lastActivity = detail?.activity[detail.activity.length - 1] ?? null;
  const lastActivityScrollKey = lastActivity
    ? `${lastActivity.id}:${lastActivity.position ?? ""}:${lastActivity.text.length}`
    : "";

  useEffect(() => {
    if (!lastActivityScrollKey) return;
    feedEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [lastActivityScrollKey]);

  function handleSelectImages(files: File[]) {
    if (files.length === 0) return;
    if (!currentHarness?.supports_images) {
      setError(`${currentHarness?.display_name ?? "This coding tool"} can't read pictures. Choose another AI model to share one.`);
      return;
    }
    if (attachedImages.length >= 8) {
      setError("Attach up to 8 pictures per message.");
      return;
    }
    const allowed = files.filter(
      (f) => f.type === "image/png" || f.type === "image/jpeg",
    );
    if (allowed.length < files.length) {
      setError("Attach a PNG or JPEG picture.");
    }
    for (const file of allowed.slice(0, Math.max(0, 8 - attachedImages.length))) {
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === "string") {
          setAttachedImages((prev) => [
            ...prev.slice(0, 7),
            { name: file.name, dataUrl: reader.result as string },
          ]);
        }
      };
      reader.readAsDataURL(file);
    }
  }

  async function addFolderPath(path: string, machineId?: string) {
    setBusy(true);
    setError("");
    try {
      const created = await createWorkProject({ root_path: path, machine_id: machineId });
      const nextProjects = await listWorkProjects();
      setProjects(nextProjects);
      setSelectedProjectId(created.id);
      writeStorage(LAST_PROJECT_KEY, created.id);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void addFolderPath(path, machineId)));
    } finally {
      setBusy(false);
    }
  }

  async function handleChooseFolder(machineId?: string) {
    setError("");
    const isThisDesktop =
      isDesktopApp() &&
      (!machineId || !localDesktopMachineId || machineId === localDesktopMachineId);
    if (isThisDesktop) {
      const picked = await pickDesktopFolder();
      if (picked.supported) {
        if (picked.path) {
          await addFolderPath(picked.path, machineId ?? localDesktopMachineId ?? undefined);
        }
        return;
      }
    }
    setFolderDialogMachineId(machineId);
    setFolderDialogOpen(true);
  }

  async function handleSend(mode: "send" | "steer" | "queue", retry?: UnsentWorkMessage) {
    const images = retry?.images ?? attachedImages;
    const text =
      retry?.text ?? (draft.trim() || (images.length > 0 ? "Inspect the attached image(s)." : ""));
    if (!text) return;
    // A failed message moves to the "didn't send" banner so the box is free; Edit brings it back.
    const failed = (err: unknown) => {
      setError(err);
      setUnsent({ text: retry?.text ?? draft, images, mode });
      if (!retry) {
        setDraft("");
        setAttachedImages([]);
      }
    };
    discardedMessage.clear();

    if (isNew) {
      if (!selectedProjectId) {
        await handleChooseFolder();
        return;
      }
      const chosen = decodeModelSelection(selectedModelKey || pickInitialModel(harnesses));
      const harnessId = chosen.harness || harnesses[0]?.id || "kadan";
      const harnessInfo = harnesses.find((h) => h.id === harnessId) ?? null;
      const modelId = chosen.model || harnessInfo?.default_model || null;
      setBusy(true);
      setError("");
      try {
        const created = await createWorkThread({
          project_id: selectedProjectId,
          harness: harnessId,
          model: modelId,
          model_options: {
            ...selectedOptions,
            permission_mode: permissionMode,
          },
          prompt: text,
          images:
            harnessInfo?.supports_images && images.length > 0
              ? images.map((img) => img.dataUrl)
              : undefined,
        });
        writeStorage(LAST_PROJECT_KEY, selectedProjectId);
        writeStorage(LAST_MODEL_KEY, encodeModelSelection(harnessId, modelId));
        setUnsent(null);
        if (!retry) {
          setDraft("");
          setAttachedImages([]);
        }
        onChanged();
        onThreadCreated?.(created.id);
      } catch (err) {
        failed(err);
      } finally {
        setBusy(false);
      }
      return;
    }

    if (!threadId) return;
    // Live steering is text-only; always queue image-bearing follow-ups so attachments are preserved.
    const effectiveMode = mode === "steer" && images.length > 0 ? "queue" : mode;
    setBusy(true);
    setError("");
    try {
      await sendWorkMessage(threadId, {
        prompt: text,
        mode: effectiveMode,
        images: images.length > 0 ? images.map((img) => img.dataUrl) : undefined,
      });
      setUnsent(null);
      if (!retry) {
        setDraft("");
        setAttachedImages([]);
      }
      await load(false);
      onChanged();
    } catch (err) {
      failed(err);
    } finally {
      setBusy(false);
    }
  }

  async function handleInterrupt() {
    if (!threadId) return;
    setBusy(true);
    setError("");
    try {
      await interruptWorkThread(threadId);
      await load(false);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleInterrupt()));
    } finally {
      setBusy(false);
    }
  }

  async function handleOrganize(
    action: "default" | "snooze" | "settle" | "unsettle",
    extra?: { snooze_minutes?: number; snoozed_until?: string },
  ) {
    if (!threadId) return;
    setBusy(true);
    setError("");
    setTaskMenuOpen(false);
    try {
      await organizeWorkThread(threadId, { action, ...extra });
      await load(false);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleOrganize(action, extra)));
    } finally {
      setBusy(false);
    }
  }

  async function handleRespond(requestId: string, response: Record<string, unknown>) {
    if (!threadId) return;
    setBusy(true);
    setError("");
    try {
      await respondWorkPendingRequest(threadId, requestId, response);
      await load(false);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleRespond(requestId, response)));
    } finally {
      setBusy(false);
    }
  }

  async function handleHarnessOrModelChange(
    nextHarness: string,
    nextModel: string | null,
    nextOptions: Record<string, unknown>,
  ) {
    const mergedOptions: Record<string, unknown> = {
      ...nextOptions,
      permission_mode: permissionMode,
    };
    if (isNew) {
      const encoded = encodeModelSelection(nextHarness, nextModel);
      setSelectedModelKey(encoded);
      setSelectedOptions(mergedOptions);
      writeStorage(LAST_MODEL_KEY, encoded);
      writeModelOptions(mergedOptions);
      return;
    }
    if (!detail || !threadId) return;
    setBusy(true);
    setError("");
    try {
      await updateWorkThread(threadId, {
        harness: nextHarness,
        model: nextModel,
        model_options: mergedOptions,
        expected_version: detail.thread.version,
      });
      writeStorage(LAST_MODEL_KEY, encodeModelSelection(nextHarness, nextModel));
      writeModelOptions(mergedOptions);
      await load(false);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleHarnessOrModelChange(nextHarness, nextModel, nextOptions)));
    } finally {
      setBusy(false);
    }
  }

  async function handleToggleFullAccess() {
    const nextMode: WorkPermissionMode = permissionMode === "full_auto" ? "ask" : "full_auto";
    const nextOptions: Record<string, unknown> = {
      ...activeOptions,
      permission_mode: nextMode,
    };
    if (isNew) {
      setSelectedOptions(nextOptions);
      return;
    }
    if (!detail || !threadId) return;
    setBusy(true);
    setError("");
    try {
      await updateWorkThread(threadId, {
        model_options: nextOptions,
        expected_version: detail.thread.version,
      });
      await load(false);
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleToggleFullAccess()));
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete() {
    if (!threadId) return;
    setBusy(true);
    setError("");
    try {
      await deleteWorkThread(threadId);
      setConfirmDelete(false);
      onDeleted();
    } catch (err) {
      // ConfirmDialog shows the problem and stays open.
      setBusy(false);
      throw err;
    }
  }

  if (!isNew && loading && !detail) {
    return (
      <Loading fill>Loading task…</Loading>
    );
  }

  if (!isNew && !detail) {
    return (
      <div className="center-stage">
        <h2>Can't open this task</h2>
        <ProblemMessage
          error={error || SOMETHING_WENT_WRONG}
          about={{ item: "task" }}
          onRetry={error ? undefined : () => void load(true)}
          actions={onStartNew && (
            <button type="button" onClick={onStartNew}>
              New task
            </button>
          )}
        />
      </div>
    );
  }

  const thread = detail?.thread ?? null;
  const project = detail?.project ?? projects.find((p) => p.id === selectedProjectId) ?? null;
  const rawActivity = mergeWorkActivity(earlierActivity, detail?.activity ?? []);
  const earliestPosition =
    rawActivity.length > 0 && typeof rawActivity[0]?.position === "number"
      ? rawActivity[0].position
      : 0;
  const contextNearlyFull = isContextNearlyFull(extractContextUsage(rawActivity));
  const turns = groupWorkTurns(coalesceWorkActivity(rawActivity));
  const runStatuses = new Map((detail?.runs ?? []).map((run) => [run.id, run.status]));
  const turnStatus = (turn: WorkTurn, index: number): WorkRunStatus => {
    const known = turn.runId ? runStatuses.get(turn.runId) : undefined;
    if (known) return known;
    if (index === turns.length - 1 && thread) return thread.run_status;
    return turn.problems.length > 0 ? "failed" : "completed";
  };

  async function handleLoadEarlier() {
    if (!threadId || loadingEarlier || earliestPosition <= 0) return;
    setLoadingEarlier(true);
    setError("");
    try {
      const older = await listWorkActivity(threadId, {
        before_position: earliestPosition,
        limit: 200,
      });
      if (older.length > 0) {
        setEarlierActivity((prev) => mergeWorkActivity(older, prev));
      }
    } catch (err) {
      setError(retryable(err, () => void handleLoadEarlier()));
    } finally {
      setLoadingEarlier(false);
    }
  }
  const pending = thread ? pendingRequestsFor(thread) : [];
  const progressStatus = thread ? workProgressStatus(thread.run_status) : null;

  const decodedSelection = decodeModelSelection(selectedModelKey);
  const activeHarnessId = thread ? thread.harness : decodedSelection.harness;
  const currentHarness = harnesses.find((h) => h.id === activeHarnessId) ?? null;
  const activeModelId = thread
    ? (thread.model ?? currentHarness?.default_model ?? null)
    : decodedSelection.model;
  const activeOptions = thread ? (thread.model_options ?? {}) : selectedOptions;
  const permissionMode = permissionModeOf(activeOptions, defaultPermissionMode);

  const targetMachineId = thread
    ? (thread.machine_id ?? project?.machine_id ?? null)
    : (project?.machine_id ?? null);
  const targetMachineRecord = targetMachineId
    ? (machines.find((m) => m.id === targetMachineId) ?? null)
    : null;
  const targetMachineName =
    targetMachineRecord?.display_name ??
    thread?.machine_name ??
    project?.machine_name ??
    null;
  const targetMachineOffline = Boolean(
    targetMachineId &&
      (targetMachineRecord
        ? !targetMachineRecord.online
        : thread
          ? thread.machine_online === false
          : project?.machine_online === false),
  );
  const unavailableHarnessNotice =
    !targetMachineOffline && currentHarness && currentHarness.auth.status !== "ready"
      ? describeHarnessUnavailableOnMachine(currentHarness, targetMachineName)
      : null;
  const sendBlocked = targetMachineOffline || Boolean(unavailableHarnessNotice);
  const canSend =
    !busy && !sendBlocked && (draft.trim().length > 0 || attachedImages.length > 0);
  const followUpMode =
    currentHarness?.supports_steer && attachedImages.length === 0 ? "steer" : "queue";

  const startedByLabel = thread
    ? thread.origin_participant_id
      ? (participantNames?.[thread.origin_participant_id] ?? "External agent")
      : thread.origin_agent_key
        ? (agentName || thread.origin_agent_key)
        : null
    : null;

  const runsOn = runsOnLabel(machines, currentHarness, targetMachineName);
  const settingsLocked = busy || active;
  const lockedTitle = active ? "You can change this when the current step finishes." : undefined;
  const composerMenu = [
    ...(active && currentHarness?.supports_steer
      ? [{
          label: "Send now",
          title: attachedImages.length > 0
            ? "Messages with pictures are sent after this step."
            : "Your coding tool reads this right away.",
          disabled: busy || sendBlocked || !draft.trim() || attachedImages.length > 0,
          onSelect: () => void handleSend("steer"),
        }]
      : []),
    ...(active
      ? [{
          label: "Send after this step",
          disabled: !canSend,
          onSelect: () => void handleSend("queue"),
        }]
      : []),
    ...(currentHarness?.supports_images
      ? [{
          label: "Attach pictures…",
          disabled: busy || attachedImages.length >= 8,
          onSelect: () => imageInputRef.current?.click(),
        }]
      : []),
  ];
  const fullAccess = permissionMode === "full_auto";

  const composer = (
    <ChatComposer
      className={`work-composer-dock ${isNew ? "is-new" : ""} ${sendBlocked ? "is-blocked" : ""}`}
      label="Message"
      rows={isNew ? 3 : 2}
      autoFocus={isNew}
      value={draft}
      onChange={setDraft}
      placeholder={
        active
          ? "Add a message while this task runs…"
          : isNew
            ? "Describe what you'd like done…"
            : "Ask a question or request a change…"
      }
      onSubmit={() => void handleSend(active ? followUpMode : "send")}
      canSend={canSend}
      onStop={active ? () => void handleInterrupt() : undefined}
      stopDisabled={busy}
      more={composerMenu}
      onFiles={busy ? undefined : handleSelectImages}
      tools={<>
        {currentHarness?.supports_images && (
          <input
            ref={imageInputRef}
            type="file"
            multiple
            hidden
            accept="image/png,image/jpeg"
            aria-label="Attach pictures"
            onChange={(event) => {
              handleSelectImages(Array.from(event.target.files ?? []));
              event.target.value = "";
            }}
          />
        )}
        <button
          type="button"
          className={`work-access-btn ${fullAccess ? "is-full-access" : ""}`}
          aria-pressed={!fullAccess}
          disabled={settingsLocked}
          title={
            lockedTitle ??
            (fullAccess
              ? "Your coding tool makes changes without asking. Click to have it ask first."
              : "Your coding tool asks before it changes files or runs commands. Click to stop it asking.")
          }
          onClick={() => void handleToggleFullAccess()}
        >
          {fullAccess ? <ShieldOff size={14} aria-hidden="true" /> : <Shield size={14} aria-hidden="true" />}
          <span>{fullAccess ? "Not asking before changes" : "Ask me before making changes"}</span>
        </button>
      </>}
      actions={
        <ModelPicker
          harnesses={harnesses}
          harnessId={activeHarnessId}
          modelId={activeModelId}
          options={activeOptions}
          machineName={targetMachineName}
          disabled={busy || active}
          onChange={(h, m, o) => void handleHarnessOrModelChange(h, m, o)}
          onOpenChange={(nextOpen) => {
            if (nextOpen) void refreshHarnesses();
          }}
          onOpenSettings={onOpenSettings && (() => onOpenSettings("coding-tools"))}
        />
      }
      problem={<ProblemMessage className="work-problem" error={error} about={{ item: "task" }} retrying={busy}
        onDismiss={() => setError("")} />}
      unsent={unsent && !busy ? {
        content: unsent.text,
        details: unsent.images.length > 0 && (
          <div className="work-image-chips">
            {unsent.images.map((img, idx) => (
              <span key={`${img.name}-${idx}`} className="work-image-chip">
                <img src={img.dataUrl} alt="" />
                <span className="work-image-chip-name">{img.name}</span>
              </span>
            ))}
          </div>
        ),
        retryDisabled: sendBlocked,
        onRetry: () => void handleSend(unsent.mode, unsent),
        onEdit: () => {
          setDraft((current) => current ? `${current}\n${unsent.text}` : unsent.text);
          setAttachedImages((current) => [...current, ...unsent.images].slice(0, 8));
          setUnsent(null);
        },
        onDiscard: () => {
          setUnsent(null);
          discardedMessage.discard(unsent);
        },
      } : null}
      discarded={discardedMessage.notice}
      status={progressStatus && (
        <p className="composer-status" role="status">{progressStatus}</p>
      )}
      notices={<>
        {pending.length > 0 && (
          <div className="work-pending-stack">
            {pending.map((req) => (
              <PendingCard
                key={req.id}
                request={req}
                codingTool={currentHarness?.display_name ?? null}
                busy={busy}
                onRespond={handleRespond}
              />
            ))}
          </div>
        )}
        {!isNew && contextNearlyFull && (
          <Notice
            tone="warning"
            actions={onStartNew && (
              <button type="button" onClick={onStartNew}>
                New task
              </button>
            )}
          >
            This task is getting long. A new task may work better.
          </Notice>
        )}
        {targetMachineOffline && (
          <Notice>
            {targetMachineName || "That computer"} is offline. Open Kadan on{" "}
            {targetMachineName ? "that computer" : "it"} to continue.
          </Notice>
        )}
        {unavailableHarnessNotice && (
          <Notice
            tone="warning"
            actions={onOpenSettings && (
              <button type="button" onClick={() => onOpenSettings("coding-tools")}>
                Open Coding tools
              </button>
            )}
          >
            {unavailableHarnessNotice}
            <ProblemDetails detail={currentHarness?.auth.message} />
          </Notice>
        )}
      </>}
      context={attachedImages.length > 0 && (
        <div className="work-image-chips">
          {attachedImages.map((img, idx) => (
            <span key={`${img.name}-${idx}`} className="work-image-chip">
              <img src={img.dataUrl} alt="" />
              <span className="work-image-chip-name">{img.name}</span>
              <button
                type="button"
                className="icon"
                aria-label={`Remove ${img.name}`} title={`Remove ${img.name}`}
                onClick={() => setAttachedImages((prev) => prev.filter((_, i) => i !== idx))}
              >
                <X size={12} />
              </button>
            </span>
          ))}
        </div>
      )}
      footer={
        <div className="work-composer-meta">
          {isNew ? (
            <ProjectPicker
              projects={projects}
              machines={machines}
              value={selectedProjectId}
              disabled={busy}
              onChange={(id) => {
                setSelectedProjectId(id);
                writeStorage(LAST_PROJECT_KEY, id);
              }}
              onAddFolder={(machineId) => void handleChooseFolder(machineId)}
              onManage={onOpenSettings && (() => onOpenSettings("computers"))}
            />
          ) : (
            project && (
              <span className="work-meta-item">
                <Folder size={14} aria-hidden="true" />
                {project.title}
              </span>
            )
          )}
          <span className="work-meta-spacer" />
          {runsOn && <span className="work-meta-item">{runsOn}</span>}
        </div>
      }
    />
  );

  const folderDialogMachine = folderDialogMachineId
    ? (machines.find((m) => m.id === folderDialogMachineId) ?? null)
    : null;

  const dialogs = (
    <>
      {folderDialogOpen && (
        <FolderPickerDialog
          machineId={folderDialogMachineId}
          machineName={folderDialogMachine?.display_name}
          machines={machines}
          onSelect={(path, machineId) => {
            setFolderDialogOpen(false);
            setFolderDialogMachineId(undefined);
            void addFolderPath(path, machineId);
          }}
          onClose={() => {
            setFolderDialogOpen(false);
            setFolderDialogMachineId(undefined);
          }}
        />
      )}
      {confirmDelete && (
        <ConfirmDialog
          title={thread ? `Delete "${thread.title}"?` : "Delete this task?"}
          message="Its history is deleted, but your folder and files stay. This can't be undone."
          confirm="Delete"
          onConfirm={handleDelete}
          onClose={() => setConfirmDelete(false)}
        />
      )}
    </>
  );

  if (isNew) {
    return (
      <div className="work-thread-view is-new">
        <div className="work-new-stage">
          {newThreadHeader}
          <h1 className="work-new-title">What would you like done?</h1>
          {!project && !loading ? (
            <button
              type="button"
              className="work-new-sub work-new-add"
              disabled={busy}
              onClick={() => void handleChooseFolder()}
            >
              <FolderPlus size={15} />
              Choose a folder
            </button>
          ) : project ? (
            <p className="work-new-sub">
              In <span className="work-new-project">{project.title}</span>
            </p>
          ) : (
            <p className="work-new-sub" aria-hidden="true">&nbsp;</p>
          )}
          {composer}
        </div>
        {dialogs}
      </div>
    );
  }

  return (
    <div className="work-thread-view">
      {thread && (
        <header className="work-thread-header">
          <div className="work-thread-heading">
            <h2 title={thread.title}>{thread.title}</h2>
            {project && (
              <span className="work-header-project">
                {project.title}
                {targetMachineName && machines.length > 1 && (
                  <>
                    {" · "}
                    <span className="work-header-computer">
                      <span
                        className={`work-machine-dot ${targetMachineOffline ? "is-offline" : "is-online"}`}
                        aria-hidden="true"
                      />
                      <Monitor size={11} aria-hidden="true" />
                      {targetMachineName}
                    </span>
                  </>
                )}
              </span>
            )}
            {startedByLabel && (
              <StatusPill>
                <Bot size={12} aria-hidden="true" />
                Started by {startedByLabel}
              </StatusPill>
            )}
            <StatusPill tone={runStatusTone(thread.run_status)}>{workStatusLabel(thread.run_status)}</StatusPill>
            {thread.bucket === "snoozed" && (
              <StatusPill>
                <AlarmClock size={12} aria-hidden="true" />
                {laterUntilLabel(thread.snoozed_until)}
              </StatusPill>
            )}
          </div>

          <div className="work-thread-controls">
            <div className="work-task-menu" ref={taskMenuRef}>
              <button
                type="button"
                className="icon work-header-btn"
                disabled={busy}
                aria-label="Task options"
                title="Task options"
                aria-haspopup="menu"
                aria-expanded={taskMenuOpen}
                onClick={() => {
                  setTaskMenuStep("main");
                  setTaskMenuOpen((open) => !open);
                }}
              >
                <Ellipsis size={16} aria-hidden="true" />
              </button>
              {taskMenuOpen && (
                <div className={`menu work-task-menu-pop is-${taskMenuPlacement}`} role="menu" aria-label="Task options">
                  {taskMenuStep === "main" && (
                    <>
                      <button type="button" role="menuitem" onClick={() => setTaskMenuStep("later")}>
                        Move to Later…
                      </button>
                      {thread.bucket === "snoozed" && (
                        <button type="button" role="menuitem" onClick={() => void handleOrganize("default")}>
                          Bring back now
                        </button>
                      )}
                      {thread.bucket === "settled" ? (
                        <button type="button" role="menuitem" onClick={() => void handleOrganize("unsettle")}>
                          Reopen
                        </button>
                      ) : (
                        <button type="button" role="menuitem" onClick={() => void handleOrganize("settle")}>
                          Mark done
                        </button>
                      )}
                      <hr />
                      <button
                        type="button"
                        role="menuitem"
                        className="danger"
                        onClick={() => {
                          setTaskMenuOpen(false);
                          setConfirmDelete(true);
                        }}
                      >
                        Delete…
                      </button>
                    </>
                  )}
                  {taskMenuStep === "later" && (
                    <>
                      <button type="button" className="work-task-menu-back" onClick={() => setTaskMenuStep("main")}>
                        <ArrowLeft size={14} aria-hidden="true" />
                        Move to Later
                      </button>
                      {laterPresets().map((preset) => (
                        <button
                          key={preset.label}
                          type="button"
                          role="menuitem"
                          onClick={() => {
                            const { label: _label, ...when } = preset;
                            void handleOrganize("snooze", when);
                          }}
                        >
                          {preset.label}
                        </button>
                      ))}
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => {
                          const start = defaultPickedTime();
                          setPickedTime(`${start.date}T${start.time}`);
                          setTaskMenuStep("pick");
                        }}
                      >
                        Pick a time…
                      </button>
                    </>
                  )}
                  {taskMenuStep === "pick" && (() => {
                    const [date = "", time = ""] = pickedTime.split("T");
                    const until = pickedTimeIso(date, time);
                    return (
                      <form
                        className="work-later-pick"
                        onSubmit={(event) => {
                          event.preventDefault();
                          if (until) void handleOrganize("snooze", { snoozed_until: until });
                        }}
                      >
                        <button type="button" className="work-task-menu-back" onClick={() => setTaskMenuStep("later")}>
                          <ArrowLeft size={14} aria-hidden="true" />
                          Pick a time
                        </button>
                        <label>
                          <span>Date</span>
                          <input
                            type="date"
                            value={date}
                            onChange={(event) => setPickedTime(`${event.target.value}T${time}`)}
                          />
                        </label>
                        <label>
                          <span>Time</span>
                          <input
                            type="time"
                            value={time}
                            onChange={(event) => setPickedTime(`${date}T${event.target.value}`)}
                          />
                        </label>
                        {!until && date && time && (
                          <p className="work-later-hint" role="status">Pick a later time.</p>
                        )}
                        <Button variant="primary" type="submit" disabled={!until}>
                          Move to Later
                        </Button>
                      </form>
                    );
                  })()}
                </div>
              )}
            </div>
          </div>
        </header>
      )}

      <div className="work-activity-feed">
        <div className="work-activity-inner">
          {earliestPosition > 0 && (
            <button
              type="button"
              className="work-load-earlier"
              disabled={loadingEarlier}
              onClick={() => void handleLoadEarlier()}
            >
              {loadingEarlier ? "Loading earlier activity…" : "Show earlier activity"}
            </button>
          )}
          {turns.length === 0 ? (
            <p className="work-empty-feed">Send a message to get started.</p>
          ) : (
            turns.map((turn, index) => (
              <TurnView key={turn.id} turn={turn} status={turnStatus(turn, index)} />
            ))
          )}
          <div ref={feedEndRef} />
        </div>
      </div>

      {composer}
      {dialogs}
    </div>
  );
}
