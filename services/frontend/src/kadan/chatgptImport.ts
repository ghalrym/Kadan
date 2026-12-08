// Validates, uploads, inspects, and polls ChatGPT data export .zip imports.
// Local pre-validation reads only the 4-byte ZIP header and (when available) the ZIP Central Directory
// so multi-gigabyte exports validate instantly, then streams the archive to Kadan API without buffering in RAM.

import { agentPath, api, ApiError, resolveKadanApiUrl } from "./api.ts";

export type ChatGptImportCategoryId =
  | "dot_chat"
  | "regular_chat"
  | "spaces_pages"
  | "images_library"
  | "sites";

export interface ChatGptImportCategoryMeta {
  id: ChatGptImportCategoryId;
  label: string;
  description: string;
}

export const CHATGPT_IMPORT_CATEGORIES: readonly ChatGptImportCategoryMeta[] = [
  {
    id: "dot_chat",
    label: "Dot Chat",
    description: "Your main chat history and rebuilt memories.",
  },
  {
    id: "regular_chat",
    label: "Regular Chat",
    description: "Individual ChatGPT conversations from your history.",
  },
  {
    id: "spaces_pages",
    label: "Space",
    description: "Brings your ChatGPT spaces, pages, and slide decks directly into Kadan Space.",
  },
  {
    id: "images_library",
    label: "Images & library files",
    description: "Saved files and generated images from your library.",
  },
  {
    id: "sites",
    label: "Sites",
    description: "Saved ChatGPT Sites and app bundles.",
  },
] as const;

export interface ChatGptCategoryDetection {
  /** Whether matching entries were found in the zip, or null if the archive index wasn't read. */
  present: boolean | null;
  /** Short plain-language badge such as "199 pages", "1,200 files", or "Found". */
  summary: string | null;
}

export type ChatGptImportSummary = Record<ChatGptImportCategoryId, ChatGptCategoryDetection>;

export interface ChatGptExportSelection<F = File> {
  file: F;
  name: string;
  size: number;
  summary: ChatGptImportSummary;
}

export type ChatGptExportResult<F = File> =
  | { kind: "zip"; selection: ChatGptExportSelection<F> }
  | { kind: "error"; message: string; detail?: string };

/** The plain-language heading shown whenever the chosen file isn't a valid .zip archive. */
export const NOT_A_CHATGPT_ZIP = "Please choose a ChatGPT export .zip file.";

/** Standard ZIP local-file, empty-archive, and spanned-archive 4-byte signatures. */
const ZIP_SIGNATURES: readonly (readonly [number, number, number, number])[] = [
  [0x50, 0x4b, 0x03, 0x04],
  [0x50, 0x4b, 0x05, 0x06],
  [0x50, 0x4b, 0x07, 0x08],
];

const EOCD_SIGNATURE = 0x06054b50;
const ZIP64_EOCD_LOCATOR_SIGNATURE = 0x07064b50;
const ZIP64_EOCD_SIGNATURE = 0x06064b50;
const CENTRAL_DIR_SIGNATURE = 0x02014b50;
const MAX_EOCD_SEARCH = 65_557;
const MAX_CENTRAL_DIR_BYTES = 8 * 1024 * 1024;

export function hasZipSignature(bytes: Uint8Array): boolean {
  if (bytes.length < 4) return false;
  return ZIP_SIGNATURES.some(
    ([b0, b1, b2, b3]) => bytes[0] === b0 && bytes[1] === b1 && bytes[2] === b2 && bytes[3] === b3,
  );
}

export function formatExportSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const decimals = unit === 0 ? 0 : value >= 100 ? 0 : 1;
  return `${value.toFixed(decimals)} ${units[unit]}`;
}

export function unknownImportSummary(): ChatGptImportSummary {
  return {
    dot_chat: { present: null, summary: null },
    regular_chat: { present: null, summary: null },
    spaces_pages: { present: null, summary: null },
    images_library: { present: null, summary: null },
    sites: { present: null, summary: null },
  };
}

export function defaultSelectedCategories(summary: ChatGptImportSummary): ChatGptImportCategoryId[] {
  const present = CHATGPT_IMPORT_CATEGORIES
    .filter((cat) => summary[cat.id].present !== false)
    .map((cat) => cat.id);
  return present.length ? present : CHATGPT_IMPORT_CATEGORIES.map((cat) => cat.id);
}

/** Strip an optional single top-level wrapper folder (e.g. "ChatGPT Data Export/group_chats.json"). */
function normalizeExportEntries(paths: readonly string[]): string[] {
  const cleaned = paths
    .map((raw) => raw.replaceAll("\\", "/").replace(/^\/+/, ""))
    .filter((p) => p && !p.startsWith("__MACOSX/"));
  if (!cleaned.length) return [];
  const firstSegments = new Set(cleaned.map((p) => (p.includes("/") ? p.slice(0, p.indexOf("/")) : "")));
  if (firstSegments.size === 1) {
    const [prefix] = firstSegments;
    const reserved = new Set(["pages", "spaces", "sites", "dalle-generations"]);
    if (prefix && !reserved.has(prefix.toLowerCase())) {
      return cleaned.map((p) => p.slice(prefix.length + 1)).filter(Boolean);
    }
  }
  return cleaned;
}

function plural(count: number, singular: string, pluralWord = `${singular}s`): string {
  return `${count.toLocaleString("en-US")} ${count === 1 ? singular : pluralWord}`;
}

/** Summarize which ChatGPT export categories exist from the list of file paths inside a .zip archive. */
export function summarizeChatGptZipEntries(paths: readonly string[]): ChatGptImportSummary {
  const entries = normalizeExportEntries(paths);
  if (!entries.length) return unknownImportSummary();

  let hasDotChat = false;
  let regularChatFiles = 0;
  const pageIds = new Set<string>();
  const spaceIds = new Set<string>();
  let hasLibraryIndex = false;
  let mediaFiles = 0;
  const siteRepos = new Set<string>();
  let hasSitesDir = false;

  for (const entry of entries) {
    if (entry.endsWith("/")) continue;
    const lower = entry.toLowerCase();

    if (lower === "group_chats.json") {
      hasDotChat = true;
      continue;
    }
    if (/^conversations(?:-\d+)?\.json$/.test(lower)) {
      regularChatFiles += 1;
      continue;
    }
    if (lower.startsWith("pages/")) {
      const rest = entry.slice("pages/".length);
      const slash = rest.indexOf("/");
      if (slash > 0) pageIds.add(rest.slice(0, slash));
      continue;
    }
    if (lower.startsWith("spaces/")) {
      const rest = entry.slice("spaces/".length);
      const slash = rest.indexOf("/");
      if (slash > 0) spaceIds.add(rest.slice(0, slash));
      continue;
    }
    if (lower === "library_files.json" || lower === "conversation_asset_file_names.json") {
      hasLibraryIndex = true;
      continue;
    }
    if (
      lower.startsWith("dalle-generations/") ||
      /\.(dat|png|jpe?g|webp|gif|pdf|mp4|mov|mp3|wav|ogg)$/i.test(lower)
    ) {
      mediaFiles += 1;
      continue;
    }
    if (lower.startsWith("sites/")) {
      hasSitesDir = true;
      if (lower.endsWith(".bundle") || lower.endsWith("/project.json")) {
        const parent = entry.slice(0, entry.lastIndexOf("/"));
        siteRepos.add(parent || entry);
      }
    }
  }

  const spacesSummary = pageIds.size
    ? plural(pageIds.size, "page")
    : spaceIds.size
      ? plural(spaceIds.size, "space")
      : null;

  const imagesSummary = mediaFiles
    ? plural(mediaFiles, "file")
    : hasLibraryIndex
      ? "Found"
      : null;

  const sitesSummary = siteRepos.size
    ? plural(siteRepos.size, "site")
    : hasSitesDir
      ? "Found"
      : null;

  return {
    dot_chat: {
      present: hasDotChat,
      summary: hasDotChat ? "Found" : null,
    },
    regular_chat: {
      present: regularChatFiles > 0,
      summary: regularChatFiles > 0 ? "Found" : null,
    },
    spaces_pages: {
      present: pageIds.size > 0 || spaceIds.size > 0,
      summary: spacesSummary,
    },
    images_library: {
      present: hasLibraryIndex || mediaFiles > 0,
      summary: imagesSummary,
    },
    sites: {
      present: hasSitesDir || siteRepos.size > 0,
      summary: sitesSummary,
    },
  };
}

/** Parse entry filenames from a raw ZIP Central Directory buffer. */
export function parseCentralDirectoryEntries(cdBytes: Uint8Array): string[] {
  const view = new DataView(cdBytes.buffer, cdBytes.byteOffset, cdBytes.byteLength);
  const decoder = new TextDecoder("utf-8");
  const names: string[] = [];
  let offset = 0;
  while (offset + 46 <= cdBytes.byteLength) {
    if (view.getUint32(offset, true) !== CENTRAL_DIR_SIGNATURE) break;
    const nameLen = view.getUint16(offset + 28, true);
    const extraLen = view.getUint16(offset + 30, true);
    const commentLen = view.getUint16(offset + 32, true);
    const nameStart = offset + 46;
    const nameEnd = nameStart + nameLen;
    if (nameEnd > cdBytes.byteLength) break;
    names.push(decoder.decode(cdBytes.subarray(nameStart, nameEnd)));
    offset = nameEnd + extraLen + commentLen;
  }
  return names;
}

/** Read only the ZIP End-of-Central-Directory + Central Directory slices to list archive paths without reading the payload. */
export async function listZipEntriesFromSlice(
  size: number,
  readSlice: (start: number, end: number) => Promise<Uint8Array>,
): Promise<string[] | null> {
  if (size < 22) return null;
  const tailStart = Math.max(0, size - MAX_EOCD_SEARCH);
  const tail = await readSlice(tailStart, size);
  if (tail.byteLength < 22) return null;
  const tailView = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);

  let eocdOffset = -1;
  for (let i = tail.byteLength - 22; i >= 0; i -= 1) {
    if (tailView.getUint32(i, true) === EOCD_SIGNATURE) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset < 0) return null;

  let cdSize = tailView.getUint32(eocdOffset + 12, true);
  let cdOffset = tailView.getUint32(eocdOffset + 16, true);

  // Support ZIP64 archives (common for exports approaching or exceeding 4 GB or >65k entries).
  if (cdSize === 0xffffffff || cdOffset === 0xffffffff) {
    const locatorOffset = eocdOffset - 20;
    if (locatorOffset < 0 || tailView.getUint32(locatorOffset, true) !== ZIP64_EOCD_LOCATOR_SIGNATURE) {
      return null;
    }
    const zip64EocdAbs = Number(tailView.getBigUint64(locatorOffset + 8, true));
    if (!Number.isSafeInteger(zip64EocdAbs) || zip64EocdAbs < 0 || zip64EocdAbs + 56 > size) {
      return null;
    }
    const z64 = await readSlice(zip64EocdAbs, zip64EocdAbs + 56);
    if (z64.byteLength < 56) return null;
    const z64View = new DataView(z64.buffer, z64.byteOffset, z64.byteLength);
    if (z64View.getUint32(0, true) !== ZIP64_EOCD_SIGNATURE) return null;
    cdSize = Number(z64View.getBigUint64(40, true));
    cdOffset = Number(z64View.getBigUint64(48, true));
  }

  if (
    !Number.isSafeInteger(cdSize) ||
    !Number.isSafeInteger(cdOffset) ||
    cdSize <= 0 ||
    cdSize > MAX_CENTRAL_DIR_BYTES ||
    cdOffset < 0 ||
    cdOffset + cdSize > size
  ) {
    return null;
  }

  const cdBytes = await readSlice(cdOffset, cdOffset + cdSize);
  const names = parseCentralDirectoryEntries(cdBytes);
  return names.length ? names : null;
}

export interface FileLike {
  name: string;
  size: number;
}

/** Validate the picked or dropped file list, check the ZIP header bytes, and peek at archive contents if available. */
export async function validateChatGptExportZip<F extends FileLike>(
  files: readonly F[],
  readHeader: (file: F) => Promise<Uint8Array>,
  readSlice?: (file: F, start: number, end: number) => Promise<Uint8Array>,
): Promise<ChatGptExportResult<F>> {
  if (!files.length) {
    return {
      kind: "error",
      message: NOT_A_CHATGPT_ZIP,
      detail: "No file was selected.",
    };
  }
  if (files.length > 1) {
    return {
      kind: "error",
      message: "Please choose one .zip file at a time.",
      detail: "Drop or pick the single .zip file from your ChatGPT data export.",
    };
  }
  const file = files[0];
  if (!/\.zip$/i.test(file.name.trim())) {
    return {
      kind: "error",
      message: NOT_A_CHATGPT_ZIP,
      detail: `“${file.name}” does not end in .zip.`,
    };
  }
  if (file.size <= 0) {
    return {
      kind: "error",
      message: "That zip file is empty.",
      detail: `“${file.name}” has no data inside.`,
    };
  }
  try {
    const header = await readHeader(file);
    if (!hasZipSignature(header)) {
      return {
        kind: "error",
        message: "That file doesn't look like a valid zip archive.",
        detail: `Could not find a zip header in “${file.name}”.`,
      };
    }
  } catch {
    return {
      kind: "error",
      message: "Couldn't read that zip file.",
      detail: "Make sure the file is still on this computer and try again.",
    };
  }

  let summary = unknownImportSummary();
  if (readSlice) {
    try {
      const entries = await listZipEntriesFromSlice(file.size, (start, end) =>
        readSlice(file, start, end),
      );
      if (entries) summary = summarizeChatGptZipEntries(entries);
    } catch {
      summary = unknownImportSummary();
    }
  }

  return {
    kind: "zip",
    selection: {
      file,
      name: file.name,
      size: file.size,
      summary,
    },
  };
}

// ── Backend API Contracts (Kadan API /api/agents/{key}/chatgpt-imports/*) ─────

export type ChatGptImportJobStatus = "queued" | "running" | "completed" | "failed";

export type ChatGptImportCategoryStatus =
  | "pending"
  | "running"
  | "completed"
  | "skipped"
  | "failed";

export interface ChatGptDotRoomCandidate {
  room_id: string;
  title: string;
  message_count: number;
  preview: string | null;
  updated_at: string | null;
  participant_count: number | null;
}

export interface ChatGptCategoryInspection {
  present: boolean;
  count: number;
  summary: string | null;
  details: Record<string, unknown>;
}

export interface ChatGptArchiveInspection {
  upload_id: string;
  filename: string;
  size_bytes: number;
  categories: Record<ChatGptImportCategoryId, ChatGptCategoryInspection>;
  dot_rooms: ChatGptDotRoomCandidate[];
  requires_dot_room_picker: boolean;
  warnings: string[];
}

export interface ChatGptImportStartRequest {
  upload_id: string;
  selected_categories: ChatGptImportCategoryId[];
  selected_dot_room_id?: string | null;
  job_id?: string;
}

export interface ChatGptImportCategoryProgress {
  status: ChatGptImportCategoryStatus;
  total_items: number;
  processed_items: number;
  imported_items: number;
  skipped_items: number;
  failed_items: number;
  memory_total: number;
  memory_processed: number;
  detail: string | null;
}

export interface ChatGptImportProgress {
  phase: string;
  current_category: ChatGptImportCategoryId | null;
  categories: Partial<Record<ChatGptImportCategoryId, ChatGptImportCategoryProgress>>;
  memory_total: number;
  memory_processed: number;
  message: string | null;
}

export interface ChatGptImportCategorySummary {
  imported: number;
  skipped: number;
  failed: number;
  memories_learned: number;
}

export interface ChatGptImportJobSummary {
  imported_count: number;
  skipped_count: number;
  failed_count: number;
  memories_learned: number;
  categories: Partial<Record<ChatGptImportCategoryId, ChatGptImportCategorySummary>>;
  warnings: string[];
  errors: string[];
  unresolved_assets: string[];
  headline: string | null;
}

export interface ChatGptImportJob {
  id: string;
  agent_key: string;
  status: ChatGptImportJobStatus;
  selected_categories: ChatGptImportCategoryId[];
  selected_dot_room_id: string | null;
  staged_zip_path: string | null;
  source_filename: string | null;
  progress: ChatGptImportProgress;
  checkpoint: Record<string, unknown>;
  summary: ChatGptImportJobSummary;
  error: string | null;
  version: number;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
}

export interface ChatGptUploadProgress {
  phase: "uploading" | "inspecting";
  loaded: number;
  total: number;
  percent: number | null;
}

export interface ChatGptUploadOptions {
  uploadId?: string;
  onProgress?: (progress: ChatGptUploadProgress) => void;
  signal?: AbortSignal;
}

function makeAbortError(): Error {
  const err = new Error("Upload aborted");
  err.name = "AbortError";
  return err;
}

function parseJsonSafe(raw: string): Record<string, unknown> {
  if (!raw) return {};
  try {
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

/**
 * Stream a ChatGPT export `.zip` directly to Kadan API's disk-backed staging and lazy inspector
 * using FormData + XMLHttpRequest so multi-GB archives never buffer into browser RAM and report
 * live upload progress identically on host and remote machines.
 */
export async function uploadAndInspectChatGptExport(
  agentKey: string,
  file: File,
  options: ChatGptUploadOptions = {},
): Promise<ChatGptArchiveInspection> {
  if (options.signal?.aborted) throw makeAbortError();

  const form = new FormData();
  form.append("file", file, file.name);
  if (options.uploadId) form.append("upload_id", options.uploadId);

  const path = `${agentPath(agentKey)}/chatgpt-imports/uploads`;
  const url = resolveKadanApiUrl(path);

  if (typeof XMLHttpRequest === "undefined") {
    options.onProgress?.({
      phase: "uploading",
      loaded: 0,
      total: file.size,
      percent: file.size > 0 ? 0 : null,
    });
    const inspected = await api<ChatGptArchiveInspection>(path, form, "POST");
    if (options.signal?.aborted) throw makeAbortError();
    options.onProgress?.({
      phase: "inspecting",
      loaded: file.size,
      total: file.size,
      percent: 100,
    });
    return inspected;
  }

  return new Promise<ChatGptArchiveInspection>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    let settled = false;

    const cleanup = () => {
      options.signal?.removeEventListener("abort", onAbort);
    };

    const fail = (error: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(error);
    };

    const succeed = (inspection: ChatGptArchiveInspection) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(inspection);
    };

    const onAbort = () => {
      try {
        xhr.abort();
      } catch {
        // Ignore abort errors on already-closed XHR.
      }
      fail(makeAbortError());
    };

    if (options.signal) {
      if (options.signal.aborted) {
        fail(makeAbortError());
        return;
      }
      options.signal.addEventListener("abort", onAbort, { once: true });
    }

    if (xhr.upload) {
      xhr.upload.onprogress = (event: ProgressEvent) => {
        const total = event.lengthComputable && event.total > 0 ? event.total : file.size;
        const loaded = Math.min(event.loaded, total || event.loaded);
        const percent = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : null;
        options.onProgress?.({
          phase: percent === 100 && total > 0 ? "inspecting" : "uploading",
          loaded,
          total,
          percent,
        });
      };
      xhr.upload.onload = () => {
        options.onProgress?.({
          phase: "inspecting",
          loaded: file.size,
          total: file.size,
          percent: 100,
        });
      };
    }

    xhr.onload = () => {
      const status = xhr.status;
      const body = parseJsonSafe(xhr.responseText);
      if (status >= 200 && status < 300) {
        succeed(body as unknown as ChatGptArchiveInspection);
        return;
      }
      const code = typeof body.code === "string" ? body.code : undefined;
      if (
        status === 401 &&
        (code === "auth_required" || code === "auth_not_configured") &&
        typeof window !== "undefined"
      ) {
        window.dispatchEvent(new CustomEvent("kadan:auth-required"));
      }
      fail(
        new ApiError(
          typeof body.detail === "string" ? body.detail : xhr.statusText || "Request failed",
          status,
          code,
        ),
      );
    };

    xhr.onerror = () => {
      fail(new ApiError("Network request failed", 0, "network"));
    };

    xhr.onabort = () => {
      fail(makeAbortError());
    };

    options.onProgress?.({
      phase: "uploading",
      loaded: 0,
      total: file.size,
      percent: file.size > 0 ? 0 : null,
    });

    xhr.open("POST", url);
    xhr.send(form);
  });
}

export function discardStagedChatGptExport(agentKey: string, uploadId: string): Promise<void> {
  return api<void>(
    `${agentPath(agentKey)}/chatgpt-imports/uploads/${encodeURIComponent(uploadId)}`,
    undefined,
    "DELETE",
  );
}

export function startChatGptImportJob(
  agentKey: string,
  request: ChatGptImportStartRequest,
): Promise<ChatGptImportJob> {
  return api<ChatGptImportJob>(`${agentPath(agentKey)}/chatgpt-imports`, request, "POST");
}

export function listChatGptImportJobs(
  agentKey: string,
  options: { status?: ChatGptImportJobStatus; limit?: number; offset?: number } = {},
): Promise<ChatGptImportJob[]> {
  const params = new URLSearchParams();
  if (options.status) params.set("status", options.status);
  if (typeof options.limit === "number") params.set("limit", String(options.limit));
  if (typeof options.offset === "number") params.set("offset", String(options.offset));
  const query = params.toString();
  return api<ChatGptImportJob[]>(
    `${agentPath(agentKey)}/chatgpt-imports${query ? `?${query}` : ""}`,
  );
}

export function getChatGptImportJob(agentKey: string, jobId: string): Promise<ChatGptImportJob> {
  return api<ChatGptImportJob>(
    `${agentPath(agentKey)}/chatgpt-imports/${encodeURIComponent(jobId)}`,
  );
}

export function isChatGptImportJobActive(
  job: Pick<ChatGptImportJob, "status"> | null | undefined,
): boolean {
  return job?.status === "queued" || job?.status === "running";
}

export async function findActiveChatGptImportJob(
  agentKey: string,
): Promise<ChatGptImportJob | null> {
  const jobs = await listChatGptImportJobs(agentKey, { limit: 10 });
  return jobs.find((job) => isChatGptImportJobActive(job)) ?? null;
}

// ── Inspection, Room Picker, Progress & Summary Helpers ───────────────────────

export function inspectionToImportSummary(
  inspection: ChatGptArchiveInspection,
): ChatGptImportSummary {
  const result = unknownImportSummary();
  for (const cat of CHATGPT_IMPORT_CATEGORIES) {
    const inspected = inspection.categories?.[cat.id];
    if (inspected) {
      result[cat.id] = {
        present: Boolean(inspected.present),
        summary: inspected.summary ?? (inspected.present ? "Found" : null),
      };
    }
  }
  return result;
}

/** Auto-select the single Dot room when only one exists; require an explicit pick when >1 exist. */
export function defaultDotRoomId(inspection: ChatGptArchiveInspection): string | null {
  if (inspection.requires_dot_room_picker) return null;
  if (inspection.dot_rooms.length === 1) return inspection.dot_rooms[0].room_id;
  return null;
}

export function needsDotRoomChoice(
  inspection: ChatGptArchiveInspection | null,
  selectedCategories: readonly ChatGptImportCategoryId[],
  selectedDotRoomId: string | null,
): boolean {
  if (!inspection) return false;
  if (!selectedCategories.includes("dot_chat")) return false;
  if (!inspection.requires_dot_room_picker) return false;
  return !selectedDotRoomId;
}

export function categoryLabel(id: ChatGptImportCategoryId): string {
  return CHATGPT_IMPORT_CATEGORIES.find((cat) => cat.id === id)?.label ?? id;
}

export function formatDotRoomMessageCount(count: number): string {
  return plural(count, "message");
}

export function formatImportPhaseLabel(job: Pick<ChatGptImportJob, "status" | "progress">): string {
  if (job.status === "queued") return "Queued…";
  if (job.status === "completed") return "Completed";
  if (job.status === "failed") return "Failed";
  const phase = (job.progress?.phase ?? "").toLowerCase();
  if (phase.includes("memor")) return "Learning memories…";
  return "Importing…";
}

export function computeOverallImportPercent(job: ChatGptImportJob): number | null {
  if (job.status === "completed") return 100;
  if (job.status === "queued") return null;

  const categories = job.selected_categories;
  if (!categories.length) return null;

  const progressMap = job.progress?.categories ?? {};
  let completedFraction = 0;
  let totalWeight = categories.length;

  for (const catId of categories) {
    const entry = progressMap[catId];
    if (!entry) continue;
    if (entry.status === "completed" || entry.status === "skipped") {
      completedFraction += 1;
    } else if (entry.status === "running") {
      if (entry.total_items > 0) {
        completedFraction += Math.min(1, entry.processed_items / entry.total_items);
      } else {
        completedFraction += 0.25;
      }
    }
  }

  const memTotal = job.progress?.memory_total ?? 0;
  const memProcessed = job.progress?.memory_processed ?? 0;
  if (memTotal > 0) {
    totalWeight += 1;
    completedFraction += Math.min(1, memProcessed / memTotal);
  }

  return Math.max(0, Math.min(100, Math.round((completedFraction / totalWeight) * 100)));
}

export function formatCategoryProgressLine(
  progress: ChatGptImportCategoryProgress | undefined,
): string {
  if (!progress) return "Waiting";
  if (progress.status === "pending") {
    return progress.total_items > 0
      ? `Waiting · ${plural(progress.total_items, "item")}`
      : "Waiting";
  }
  if (progress.status === "running") {
    if (progress.detail) return progress.detail;
    if (progress.total_items > 0) {
      return `${progress.processed_items.toLocaleString("en-US")} of ${progress.total_items.toLocaleString("en-US")}`;
    }
    return "Importing…";
  }
  if (progress.status === "skipped") {
    return progress.detail || "Nothing new to import";
  }
  if (progress.status === "failed") {
    return progress.detail || "Couldn't finish";
  }
  // completed
  const parts: string[] = [];
  if (progress.imported_items > 0) parts.push(`${progress.imported_items.toLocaleString("en-US")} new`);
  if (progress.skipped_items > 0) parts.push(`${progress.skipped_items.toLocaleString("en-US")} already imported`);
  if (progress.failed_items > 0) parts.push(`${progress.failed_items.toLocaleString("en-US")} couldn't import`);
  if (parts.length) return parts.join(" · ");
  return progress.detail || "Done";
}

export function formatCategorySummaryLine(summary: ChatGptImportCategorySummary | undefined): string {
  if (!summary) return "Done";
  const parts: string[] = [];
  if (summary.imported > 0) parts.push(`${summary.imported.toLocaleString("en-US")} new`);
  if (summary.skipped > 0) parts.push(`${summary.skipped.toLocaleString("en-US")} already imported`);
  if (summary.memories_learned > 0) {
    parts.push(`${plural(summary.memories_learned, "memory", "memories")} learned`);
  }
  if (summary.failed > 0) parts.push(`${summary.failed.toLocaleString("en-US")} couldn't import`);
  return parts.length ? parts.join(" · ") : "Nothing new to import";
}

export function formatImportCompletionHeadline(job: ChatGptImportJob, agentName: string): string {
  const custom = job.summary?.headline?.trim();
  if (custom) return custom;
  const imported = job.summary?.imported_count ?? 0;
  const skipped = job.summary?.skipped_count ?? 0;
  if (imported > 0 && skipped > 0) {
    return `Imported ${plural(imported, "new item")} into ${agentName} (${plural(skipped, "item")} already imported).`;
  }
  if (imported > 0) {
    return `Imported ${plural(imported, "item")} into ${agentName}.`;
  }
  if (skipped > 0) {
    return `Everything in this export was already imported (${plural(skipped, "item")} skipped).`;
  }
  return `Import finished for ${agentName}.`;
}

export function formatUnresolvedAssetsWarning(unresolved: readonly string[]): string | null {
  if (!unresolved.length) return null;
  if (unresolved.length === 1) {
    return "1 file or image was referenced in your chats or pages, but wasn't included in your ChatGPT export.";
  }
  return `${unresolved.length.toLocaleString("en-US")} files or images were referenced in your chats or pages, but weren't included in your ChatGPT export.`;
}

export interface ChatGptImportDestinations {
  chats: boolean;
  space: boolean;
  sites: boolean;
}

export function importDestinationsForJob(job: ChatGptImportJob): ChatGptImportDestinations {
  const selected = job.selected_categories ?? [];
  if (!selected.length) {
    return { chats: true, space: true, sites: true };
  }
  return {
    chats: selected.includes("regular_chat"),
    space: selected.includes("spaces_pages") || selected.includes("images_library"),
    sites: selected.includes("sites"),
  };
}
