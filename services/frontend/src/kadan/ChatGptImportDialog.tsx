import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Circle,
  FileArchive,
  Globe,
  LayoutGrid,
  MessageSquare,
  MinusCircle,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  CHATGPT_IMPORT_CATEGORIES,
  categoryLabel,
  computeOverallImportPercent,
  defaultDotRoomId,
  defaultSelectedCategories,
  discardStagedChatGptExport,
  findActiveChatGptImportJob,
  formatCategoryProgressLine,
  formatCategorySummaryLine,
  formatDotRoomMessageCount,
  formatExportSize,
  formatImportCompletionHeadline,
  formatImportPhaseLabel,
  formatUnresolvedAssetsWarning,
  getChatGptImportJob,
  importDestinationsForJob,
  inspectionToImportSummary,
  isChatGptImportJobActive,
  needsDotRoomChoice,
  startChatGptImportJob,
  uploadAndInspectChatGptExport,
  validateChatGptExportZip,
  type ChatGptArchiveInspection,
  type ChatGptExportSelection,
  type ChatGptImportCategoryId,
  type ChatGptImportCategoryStatus,
  type ChatGptImportJob,
  type ChatGptUploadProgress,
} from "./chatgptImport";
import Dialog from "./Dialog";
import ProblemMessage from "./ProblemMessage";
import { Button, Notice, StatusPill } from "./ui";

const DEFAULT_POLL_INTERVAL_MS = 1500;
const MAX_SHOWN_UNRESOLVED_ASSETS = 50;

interface Props {
  agentKey: string;
  agentName: string;
  onClose: () => void;
  /** An already-running job detected before opening the dialog so progress resumes immediately. */
  initialJob?: ChatGptImportJob | null;
  /** Called whenever the active or finished job changes so Settings can reflect live status. */
  onJobChange?: (job: ChatGptImportJob | null) => void;
  /** Direct native destination handoffs shown on the completed summary. */
  onOpenChats?: () => void;
  onOpenSpace?: () => void;
  onOpenSites?: () => void;
  /** Override poll cadence (mainly for unit tests). */
  pollIntervalMs?: number;
}

async function readZipSlice(file: File, start: number, end: number): Promise<Uint8Array> {
  const buffer = await file.slice(start, end).arrayBuffer();
  return new Uint8Array(buffer);
}

function isAbortError(error: unknown): boolean {
  return Boolean(
    error && typeof error === "object" && (error as { name?: unknown }).name === "AbortError",
  );
}

function CategoryStatusIcon({ status }: { status: ChatGptImportCategoryStatus }) {
  if (status === "completed") {
    return (
      <span className="chatgpt-import-step-icon is-ok" aria-label="Done">
        <CheckCircle2 size={16} aria-hidden="true" />
      </span>
    );
  }
  if (status === "running") {
    return (
      <span className="chatgpt-import-step-icon is-busy" aria-label="In progress">
        <span className="work-step-spinner small" aria-hidden="true" />
      </span>
    );
  }
  if (status === "failed") {
    return (
      <span className="chatgpt-import-step-icon is-error" aria-label="Failed">
        <AlertCircle size={16} aria-hidden="true" />
      </span>
    );
  }
  if (status === "skipped") {
    return (
      <span className="chatgpt-import-step-icon is-muted" aria-label="Skipped">
        <MinusCircle size={16} aria-hidden="true" />
      </span>
    );
  }
  return (
    <span className="chatgpt-import-step-icon is-pending" aria-label="Waiting">
      <Circle size={15} aria-hidden="true" />
    </span>
  );
}

/** Popup for uploading, inspecting, configuring, and monitoring a ChatGPT export import. */
export default function ChatGptImportDialog({
  agentKey,
  agentName,
  onClose,
  initialJob = null,
  onJobChange,
  onOpenChats,
  onOpenSpace,
  onOpenSites,
  pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
}: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const selectionSeq = useRef(0);
  const uploadAbort = useRef<AbortController | null>(null);
  const onJobChangeRef = useRef(onJobChange);

  const [dragging, setDragging] = useState(false);
  const [checking, setChecking] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<ChatGptUploadProgress | null>(null);
  const [selection, setSelection] = useState<ChatGptExportSelection<File> | null>(null);
  const [inspection, setInspection] = useState<ChatGptArchiveInspection | null>(null);
  const [selectedCategories, setSelectedCategories] = useState<ChatGptImportCategoryId[]>([]);
  const [selectedDotRoomId, setSelectedDotRoomId] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [job, setJob] = useState<ChatGptImportJob | null>(initialJob);
  const [error, setError] = useState<unknown>("");
  const [pollWarning, setPollWarning] = useState("");

  const hasSelectionRef = useRef(false);
  const jobRef = useRef(job);
  useEffect(() => {
    onJobChangeRef.current = onJobChange;
    hasSelectionRef.current = Boolean(selection || checking || uploadProgress);
    jobRef.current = job;
  });

  // Detect and resume an already-running import job when opening the dialog fresh.
  useEffect(() => {
    if (initialJob) return;
    let cancelled = false;
    void findActiveChatGptImportJob(agentKey)
      .then((active) => {
        if (cancelled || !active) return;
        if (hasSelectionRef.current || jobRef.current) return;
        setJob(active);
        onJobChangeRef.current?.(active);
      })
      .catch(() => {
        // Ignore transient lookup errors so manual file selection still works smoothly.
      });
    return () => {
      cancelled = true;
    };
  }, [agentKey, initialJob]);

  // Abort any in-flight upload when the dialog unmounts.
  useEffect(() => {
    return () => {
      uploadAbort.current?.abort();
      uploadAbort.current = null;
    };
  }, []);

  // Poll the running import job until it reaches a terminal state (completed or failed).
  const activeJobId = job && isChatGptImportJobActive(job) ? job.id : null;
  useEffect(() => {
    if (!activeJobId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const pollOnce = async () => {
      try {
        const latest = await getChatGptImportJob(agentKey, activeJobId);
        if (cancelled) return;
        setPollWarning("");
        setJob(latest);
        onJobChangeRef.current?.(latest);
        if (isChatGptImportJobActive(latest)) {
          timer = setTimeout(() => void pollOnce(), pollIntervalMs);
        }
      } catch {
        if (cancelled) return;
        setPollWarning("Still importing in the background — reconnecting for live updates…");
        timer = setTimeout(() => void pollOnce(), pollIntervalMs);
      }
    };

    timer = setTimeout(() => void pollOnce(), pollIntervalMs);
    return () => {
      cancelled = true;
      if (timer !== null) clearTimeout(timer);
    };
  }, [agentKey, activeJobId, pollIntervalMs]);

  function discardCurrentUpload(targetInspection: ChatGptArchiveInspection | null) {
    if (!targetInspection) return;
    void discardStagedChatGptExport(agentKey, targetInspection.upload_id).catch(() => {});
  }

  function resetToPicker(discardStaged = true) {
    selectionSeq.current += 1;
    uploadAbort.current?.abort();
    uploadAbort.current = null;
    if (discardStaged && inspection && !job) {
      discardCurrentUpload(inspection);
    }
    setSelection(null);
    setInspection(null);
    setSelectedCategories([]);
    setSelectedDotRoomId(null);
    setUploadProgress(null);
    setChecking(false);
    setStarting(false);
    setJob(null);
    setError("");
    setPollWarning("");
    if (fileInput.current) fileInput.current.value = "";
  }

  function handleClose() {
    uploadAbort.current?.abort();
    uploadAbort.current = null;
    if (inspection && !job) {
      discardCurrentUpload(inspection);
    }
    onClose();
  }

  async function uploadSelection(selected: ChatGptExportSelection<File>, seq: number) {
    uploadAbort.current?.abort();
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    uploadAbort.current = controller;
    setError("");
    setUploadProgress({
      phase: "uploading",
      loaded: 0,
      total: selected.size,
      percent: selected.size > 0 ? 0 : null,
    });
    try {
      const inspected = await uploadAndInspectChatGptExport(agentKey, selected.file, {
        signal: controller?.signal,
        onProgress: (progress) => {
          if (selectionSeq.current !== seq) return;
          setUploadProgress(progress);
        },
      });
      if (selectionSeq.current !== seq) {
        void discardStagedChatGptExport(agentKey, inspected.upload_id).catch(() => {});
        return;
      }
      uploadAbort.current = null;
      setUploadProgress(null);
      setInspection(inspected);
      const summary = inspectionToImportSummary(inspected);
      setSelection((current) => (current ? { ...current, summary } : current));
      setSelectedCategories(defaultSelectedCategories(summary));
      setSelectedDotRoomId(defaultDotRoomId(inspected));
    } catch (uploadError) {
      if (selectionSeq.current !== seq || isAbortError(uploadError)) return;
      uploadAbort.current = null;
      setUploadProgress(null);
      setInspection(null);
      setError(uploadError);
    }
  }

  async function pickFiles(files: readonly File[]) {
    if (!files.length) return;
    const seq = ++selectionSeq.current;
    uploadAbort.current?.abort();
    uploadAbort.current = null;
    if (inspection && !job) {
      discardCurrentUpload(inspection);
    }
    setChecking(true);
    setInspection(null);
    setSelectedDotRoomId(null);
    setUploadProgress(null);
    setError("");

    const result = await validateChatGptExportZip(
      files,
      (file) => readZipSlice(file, 0, 4),
      readZipSlice,
    );
    if (selectionSeq.current !== seq) return;
    setChecking(false);
    if (result.kind === "error") {
      setSelection(null);
      setSelectedCategories([]);
      setError({ message: result.message, detail: result.detail });
      return;
    }

    setSelection(result.selection);
    setSelectedCategories(defaultSelectedCategories(result.selection.summary));
    await uploadSelection(result.selection, seq);
  }

  function toggleCategory(id: ChatGptImportCategoryId) {
    setError("");
    setSelectedCategories((current) =>
      current.includes(id)
        ? current.filter((item) => item !== id)
        : CHATGPT_IMPORT_CATEGORIES.map((cat) => cat.id).filter(
            (catId) => catId === id || current.includes(catId),
          ),
    );
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (
      !selection ||
      !inspection ||
      checking ||
      uploadProgress ||
      starting ||
      !selectedCategories.length ||
      needsDotRoomChoice(inspection, selectedCategories, selectedDotRoomId)
    ) {
      return;
    }
    setStarting(true);
    setError("");
    try {
      const dotRoomId = selectedCategories.includes("dot_chat")
        ? selectedDotRoomId ?? defaultDotRoomId(inspection)
        : null;
      const started = await startChatGptImportJob(agentKey, {
        upload_id: inspection.upload_id,
        selected_categories: selectedCategories,
        selected_dot_room_id: dotRoomId,
      });
      setStarting(false);
      setJob(started);
      onJobChangeRef.current?.(started);
    } catch (startError) {
      setStarting(false);
      setError(startError);
    }
  }

  function openDestination(handler?: () => void) {
    if (!handler) return;
    onClose();
    handler();
  }

  // ── View 1: Live running/queued progress (NO Cancel or Pause button) ───────
  if (job && isChatGptImportJobActive(job)) {
    const overallPercent = computeOverallImportPercent(job);
    const phaseLabel = formatImportPhaseLabel(job);
    const showMemoryBar =
      (job.progress?.memory_total ?? 0) > 0 ||
      (job.progress?.memory_processed ?? 0) > 0 ||
      (job.progress?.phase ?? "").toLowerCase().includes("memor");
    const memTotal = job.progress?.memory_total ?? 0;
    const memProcessed = job.progress?.memory_processed ?? 0;
    const memPercent =
      memTotal > 0 ? Math.min(100, Math.round((memProcessed / memTotal) * 100)) : null;

    return (
      <Dialog
        title="Importing from ChatGPT"
        onClose={handleClose}
        size="medium"
        className="chatgpt-import-dialog"
      >
        <div className="chatgpt-import-progress-view">
          <div className="chatgpt-import-status-header">
            <div className="chatgpt-import-status-title">
              <StatusPill tone="busy">{phaseLabel}</StatusPill>
              {job.source_filename && (
                <strong className="chatgpt-import-source-name">{job.source_filename}</strong>
              )}
            </div>
            {overallPercent !== null && (
              <span className="chatgpt-import-percent">{overallPercent}%</span>
            )}
          </div>

          <p className="chatgpt-import-status-message">
            {job.progress?.message || `Bringing your ChatGPT export into ${agentName}…`}
          </p>

          <div
            className={`chatgpt-import-bar${overallPercent === null ? " indeterminate" : ""}`}
            role="progressbar"
            aria-label="Import progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={overallPercent ?? undefined}
          >
            <span
              className="chatgpt-import-bar-fill"
              style={overallPercent !== null ? { width: `${overallPercent}%` } : undefined}
            />
          </div>

          <ul className="chatgpt-import-step-list" aria-label="Import categories">
            {job.selected_categories.map((catId) => {
              const catProgress = job.progress?.categories?.[catId];
              const status: ChatGptImportCategoryStatus = catProgress?.status ?? "pending";
              const catPercent =
                catProgress && catProgress.total_items > 0
                  ? Math.min(
                      100,
                      Math.round((catProgress.processed_items / catProgress.total_items) * 100),
                    )
                  : null;
              const catMemTotal = catProgress?.memory_total ?? 0;
              const catMemDone = catProgress?.memory_processed ?? 0;
              return (
                <li key={catId} className={`chatgpt-import-step is-${status}`}>
                  <CategoryStatusIcon status={status} />
                  <div className="chatgpt-import-step-body">
                    <div className="chatgpt-import-step-head">
                      <strong>{categoryLabel(catId)}</strong>
                      <span className="chatgpt-import-step-detail">
                        {formatCategoryProgressLine(catProgress)}
                      </span>
                    </div>
                    {status === "running" && catPercent !== null && (
                      <div className="chatgpt-import-mini-bar" aria-hidden="true">
                        <span style={{ width: `${catPercent}%` }} />
                      </div>
                    )}
                    {(catMemTotal > 0 || catMemDone > 0) && (
                      <span className="field-hint chatgpt-import-step-memory">
                        Learning memories:{" "}
                        {catMemTotal > 0
                          ? `${catMemDone.toLocaleString("en-US")} of ${catMemTotal.toLocaleString("en-US")}`
                          : `${catMemDone.toLocaleString("en-US")} processed`}
                      </span>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>

          {showMemoryBar && (
            <div className="chatgpt-import-memory-card">
              <div className="chatgpt-import-memory-head">
                <span className="chatgpt-import-memory-label">
                  <Sparkles size={15} aria-hidden="true" />
                  <strong>Learning memories</strong>
                </span>
                <span className="chatgpt-import-step-detail">
                  {memTotal > 0
                    ? `${memProcessed.toLocaleString("en-US")} of ${memTotal.toLocaleString("en-US")}`
                    : memProcessed > 0
                      ? `${memProcessed.toLocaleString("en-US")} processed`
                      : "Processing…"}
                </span>
              </div>
              <div
                className={`chatgpt-import-bar small${memPercent === null ? " indeterminate" : ""}`}
                role="progressbar"
                aria-label="Memory learning progress"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={memPercent ?? undefined}
              >
                <span
                  className="chatgpt-import-bar-fill is-memory"
                  style={memPercent !== null ? { width: `${memPercent}%` } : undefined}
                />
              </div>
            </div>
          )}

          {pollWarning && <Notice tone="info">{pollWarning}</Notice>}

          <p className="field-hint chatgpt-import-background-note">
            You can close this window anytime — your import keeps running in the background and you
            can reopen Settings › Your agent to check progress.
          </p>

          <div className="form-actions">
            <Button variant="primary" onClick={handleClose}>
              Close
            </Button>
          </div>
        </div>
      </Dialog>
    );
  }

  // ── View 2: Completed summary + direct destination handoffs ────────────────
  if (job && job.status === "completed") {
    const summary = job.summary;
    const destinations = importDestinationsForJob(job);
    const unresolvedWarning = formatUnresolvedAssetsWarning(summary.unresolved_assets ?? []);
    const warnings = [...(summary.warnings ?? []), ...(summary.errors ?? [])];
    const showOpenChats = Boolean(onOpenChats && destinations.chats);
    const showOpenSpace = Boolean(onOpenSpace && destinations.space);
    const showOpenSites = Boolean(onOpenSites && destinations.sites);
    const hasHandoffs = showOpenChats || showOpenSpace || showOpenSites;
    const summaryCategories = job.selected_categories.length
      ? job.selected_categories
      : (Object.keys(summary.categories ?? {}) as ChatGptImportCategoryId[]);

    return (
      <Dialog
        title="Import complete"
        onClose={handleClose}
        size="medium"
        className="chatgpt-import-dialog"
      >
        <div className="chatgpt-import-summary-view">
          <div className="chatgpt-import-summary-hero">
            <span className="chatgpt-import-summary-icon" aria-hidden="true">
              <CheckCircle2 size={22} />
            </span>
            <div className="chatgpt-import-summary-copy">
              <strong>{formatImportCompletionHeadline(job, agentName)}</strong>
              {job.source_filename && (
                <span className="field-hint">{job.source_filename}</span>
              )}
            </div>
          </div>

          <div className="chatgpt-import-stats" aria-label="Import totals">
            <div className="chatgpt-import-stat is-imported">
              <span className="chatgpt-import-stat-value">
                {(summary.imported_count ?? 0).toLocaleString("en-US")}
              </span>
              <span className="chatgpt-import-stat-label">Newly imported</span>
            </div>
            <div className="chatgpt-import-stat is-skipped">
              <span className="chatgpt-import-stat-value">
                {(summary.skipped_count ?? 0).toLocaleString("en-US")}
              </span>
              <span className="chatgpt-import-stat-label">Already imported</span>
            </div>
            {((summary.memories_learned ?? 0) > 0 ||
              job.selected_categories.includes("dot_chat") ||
              job.selected_categories.includes("regular_chat")) && (
              <div className="chatgpt-import-stat is-memories">
                <span className="chatgpt-import-stat-value">
                  {(summary.memories_learned ?? 0).toLocaleString("en-US")}
                </span>
                <span className="chatgpt-import-stat-label">Memories learned</span>
              </div>
            )}
            {(summary.failed_count ?? 0) > 0 && (
              <div className="chatgpt-import-stat is-failed">
                <span className="chatgpt-import-stat-value">
                  {summary.failed_count.toLocaleString("en-US")}
                </span>
                <span className="chatgpt-import-stat-label">Couldn't import</span>
              </div>
            )}
          </div>

          {summaryCategories.length > 0 && (
            <ul className="chatgpt-import-breakdown" aria-label="Imported by category">
              {summaryCategories.map((catId) => (
                <li key={catId} className="chatgpt-import-breakdown-row">
                  <strong>{categoryLabel(catId)}</strong>
                  <span className="field-hint">
                    {formatCategorySummaryLine(summary.categories?.[catId])}
                  </span>
                </li>
              ))}
            </ul>
          )}

          {(unresolvedWarning || warnings.length > 0) && (
            <Notice tone="warning" className="chatgpt-import-warnings">
              <div className="chatgpt-import-warning-body">
                {unresolvedWarning && <p>{unresolvedWarning}</p>}
                {warnings.length > 0 && (
                  <ul className="chatgpt-import-warning-list">
                    {warnings.map((warning, idx) => (
                      <li key={idx}>{warning}</li>
                    ))}
                  </ul>
                )}
                {(summary.unresolved_assets?.length ?? 0) > 0 && (
                  <details className="chatgpt-import-warning-details">
                    <summary>Show missing file names</summary>
                    <ul>
                      {summary.unresolved_assets
                        .slice(0, MAX_SHOWN_UNRESOLVED_ASSETS)
                        .map((asset, idx) => (
                          <li key={idx}>{asset}</li>
                        ))}
                      {summary.unresolved_assets.length > MAX_SHOWN_UNRESOLVED_ASSETS && (
                        <li>
                          …and{" "}
                          {(
                            summary.unresolved_assets.length - MAX_SHOWN_UNRESOLVED_ASSETS
                          ).toLocaleString("en-US")}{" "}
                          more
                        </li>
                      )}
                    </ul>
                  </details>
                )}
              </div>
            </Notice>
          )}

          {hasHandoffs && (
            <div className="chatgpt-import-handoffs" aria-label="Open imported items">
              <span className="chatgpt-import-handoffs-label">Jump right in</span>
              <div className="chatgpt-import-handoff-buttons">
                {showOpenChats && (
                  <Button onClick={() => openDestination(onOpenChats)}>
                    <MessageSquare size={15} aria-hidden="true" />
                    Open Chats
                  </Button>
                )}
                {showOpenSpace && (
                  <Button onClick={() => openDestination(onOpenSpace)}>
                    <LayoutGrid size={15} aria-hidden="true" />
                    Open Space
                  </Button>
                )}
                {showOpenSites && (
                  <Button onClick={() => openDestination(onOpenSites)}>
                    <Globe size={15} aria-hidden="true" />
                    Open Sites
                  </Button>
                )}
              </div>
            </div>
          )}

          <div className="form-actions">
            <Button onClick={() => resetToPicker(false)}>Import another export</Button>
            <Button variant="primary" onClick={handleClose}>
              Done
            </Button>
          </div>
        </div>
      </Dialog>
    );
  }

  // ── View 3: Failed job view ────────────────────────────────────────────────
  if (job && job.status === "failed") {
    const partialImported = job.summary?.imported_count ?? 0;
    return (
      <Dialog
        title="Import couldn't finish"
        onClose={handleClose}
        size="medium"
        className="chatgpt-import-dialog"
      >
        <div className="chatgpt-import-summary-view">
          <ProblemMessage
            error={{
              message: "The ChatGPT import stopped before it finished.",
              detail: job.error || undefined,
            }}
          />
          {partialImported > 0 && (
            <Notice tone="info">
              {partialImported.toLocaleString("en-US")}{" "}
              {partialImported === 1 ? "item was" : "items were"} already saved safely. Running the
              same export again will skip what's already imported and continue from there.
            </Notice>
          )}
          <div className="form-actions">
            <Button onClick={() => resetToPicker(false)}>Try another export</Button>
            <Button variant="primary" onClick={handleClose}>
              Close
            </Button>
          </div>
        </div>
      </Dialog>
    );
  }

  // ── View 4: Pick, upload & inspect, select categories + optional Dot room ──
  const dotRoomRequired = needsDotRoomChoice(inspection, selectedCategories, selectedDotRoomId);
  const showDotRoomPicker = Boolean(
    inspection?.requires_dot_room_picker && selectedCategories.includes("dot_chat"),
  );
  const canStart = Boolean(
    selection &&
      inspection &&
      !checking &&
      !uploadProgress &&
      !starting &&
      selectedCategories.length > 0 &&
      !dotRoomRequired,
  );

  return (
    <Dialog
      title="Import from ChatGPT"
      onClose={handleClose}
      size="medium"
      className="chatgpt-import-dialog"
    >
      <form className="chatgpt-import-form" onSubmit={submit}>
        <p className="field-hint">
          Choose the <code>.zip</code> file from your ChatGPT data export, then pick what you want
          to bring into {agentName}.
        </p>

        <div
          className={`chatgpt-import-drop ${dragging ? "dragging" : ""}`}
          hidden={!!selection}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            void pickFiles(Array.from(event.dataTransfer.files ?? []));
          }}
        >
          <span className="chatgpt-import-drop-icon" aria-hidden="true">
            <Upload size={22} />
          </span>
          <p className="chatgpt-import-drop-title">Drop your ChatGPT export zip here</p>
          <p className="field-hint">
            Accepts the .zip folder downloaded from ChatGPT’s Data Export.
          </p>
          <div className="chatgpt-import-drop-actions">
            <Button disabled={checking} onClick={() => fileInput.current?.click()}>
              <FileArchive size={16} aria-hidden="true" />
              {checking ? "Checking…" : "Choose zip file"}
            </Button>
          </div>
          <input
            ref={fileInput}
            type="file"
            hidden
            accept=".zip,application/zip,application/x-zip-compressed"
            onChange={(event) => {
              void pickFiles(Array.from(event.target.files ?? []));
              event.target.value = "";
            }}
          />
        </div>

        {selection && (
          <>
            <div className="chatgpt-import-file">
              <span className="chatgpt-import-file-icon" aria-hidden="true">
                <FileArchive size={18} />
              </span>
              <span className="chatgpt-import-file-meta">
                <strong>{selection.name}</strong>
                <span className="field-hint">{formatExportSize(selection.size)}</span>
              </span>
              <button
                type="button"
                className="icon"
                aria-label="Remove selected zip file"
                title="Remove selected zip file"
                disabled={starting}
                onClick={() => resetToPicker(true)}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>

            {uploadProgress && (
              <div className="chatgpt-import-upload-status" role="status">
                <div className="chatgpt-import-upload-head">
                  <strong>
                    {uploadProgress.phase === "inspecting"
                      ? "Inspecting your export…"
                      : "Uploading export…"}
                  </strong>
                  <span className="field-hint">
                    {uploadProgress.phase === "inspecting"
                      ? "Checking chats, pages, files, and sites"
                      : uploadProgress.percent !== null
                        ? `${formatExportSize(uploadProgress.loaded)} of ${formatExportSize(uploadProgress.total)} (${uploadProgress.percent}%)`
                        : formatExportSize(uploadProgress.loaded)}
                  </span>
                </div>
                <div
                  className={`chatgpt-import-bar small${
                    uploadProgress.phase === "inspecting" || uploadProgress.percent === null
                      ? " indeterminate"
                      : ""
                  }`}
                  role="progressbar"
                  aria-label="Upload progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={
                    uploadProgress.phase === "uploading" && uploadProgress.percent !== null
                      ? uploadProgress.percent
                      : undefined
                  }
                >
                  <span
                    className="chatgpt-import-bar-fill"
                    style={
                      uploadProgress.phase === "uploading" && uploadProgress.percent !== null
                        ? { width: `${uploadProgress.percent}%` }
                        : undefined
                    }
                  />
                </div>
              </div>
            )}

            {inspection && (
              <>
                <fieldset className="chatgpt-import-options" disabled={starting}>
                  <legend>What to import</legend>
                  <ul className="chatgpt-import-checklist">
                    {CHATGPT_IMPORT_CATEGORIES.map((category) => {
                      const checked = selectedCategories.includes(category.id);
                      const detected = selection.summary[category.id];
                      const badge =
                        detected.present === false ? "Not in this export" : detected.summary;
                      return (
                        <li key={category.id}>
                          <label
                            className={`chatgpt-import-option${checked ? " selected" : ""}${
                              detected.present === false ? " missing" : ""
                            }`}
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleCategory(category.id)}
                            />
                            <span className="chatgpt-import-option-text">
                              <span className="chatgpt-import-option-head">
                                <strong>{category.label}</strong>
                                {badge && (
                                  <span
                                    className={`chatgpt-import-badge${
                                      detected.present === false ? " muted" : ""
                                    }`}
                                  >
                                    {badge}
                                  </span>
                                )}
                              </span>
                              <span className="field-hint">{category.description}</span>
                            </span>
                          </label>
                        </li>
                      );
                    })}
                  </ul>
                </fieldset>

                {showDotRoomPicker && (
                  <fieldset className="chatgpt-import-options chatgpt-import-rooms" disabled={starting}>
                    <legend>Which room is your Dot chat?</legend>
                    <p className="field-hint">
                      Your export has more than one group chat room. Choose the one that is your
                      Dot chat — other multi-person group chats will be skipped.
                    </p>
                    <ul className="chatgpt-import-checklist" role="radiogroup" aria-label="Dot chat room">
                      {inspection.dot_rooms.map((room) => {
                        const selected = selectedDotRoomId === room.room_id;
                        return (
                          <li key={room.room_id}>
                            <label
                              className={`chatgpt-import-option chatgpt-import-room${
                                selected ? " selected" : ""
                              }`}
                            >
                              <input
                                type="radio"
                                name="dot-room"
                                value={room.room_id}
                                checked={selected}
                                onChange={() => {
                                  setError("");
                                  setSelectedDotRoomId(room.room_id);
                                }}
                              />
                              <span className="chatgpt-import-option-text">
                                <span className="chatgpt-import-option-head">
                                  <strong>{room.title}</strong>
                                  <span className="chatgpt-import-badge">
                                    {formatDotRoomMessageCount(room.message_count)}
                                  </span>
                                </span>
                                {room.preview && (
                                  <span className="field-hint chatgpt-import-room-preview">
                                    {room.preview}
                                  </span>
                                )}
                              </span>
                            </label>
                          </li>
                        );
                      })}
                    </ul>
                  </fieldset>
                )}

                {inspection.warnings.length > 0 && (
                  <Notice tone="warning">
                    {inspection.warnings.join(" ")}
                  </Notice>
                )}
              </>
            )}
          </>
        )}

        <ProblemMessage
          error={error}
          onRetry={
            selection && !inspection && !uploadProgress && !checking
              ? () => {
                  const seq = ++selectionSeq.current;
                  void uploadSelection(selection, seq);
                }
              : undefined
          }
        />

        {inspection && !selectedCategories.length && (
          <Notice tone="warning">Choose at least one item above to import.</Notice>
        )}

        {dotRoomRequired && (
          <Notice tone="warning">Choose which room is your Dot chat to continue.</Notice>
        )}

        <div className="form-actions">
          <Button onClick={handleClose} disabled={starting}>
            Close
          </Button>
          <Button variant="primary" type="submit" busy={starting} busyLabel="Starting…" disabled={!canStart}>
            Start import
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
