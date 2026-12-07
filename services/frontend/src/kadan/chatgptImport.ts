// Validates and inspects a ChatGPT data export .zip selected or dropped in the Import from ChatGPT dialog.
// Reads only the 4-byte ZIP header and (when available) the ZIP Central Directory at the end of the file
// so multi-gigabyte exports stay fast without loading the archive body into memory.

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
