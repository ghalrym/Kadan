// Validates a ChatGPT data export .zip selected or dropped in the Import from ChatGPT dialog.
// Only inspects the first 4 bytes for the ZIP magic signature so multi-gigabyte exports stay instant.

export interface ChatGptExportSelection<F = File> {
  file: F;
  name: string;
  size: number;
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

export interface FileLike {
  name: string;
  size: number;
}

/** Validate the picked or dropped file list and check the ZIP header bytes without reading the full file. */
export async function validateChatGptExportZip<F extends FileLike>(
  files: readonly F[],
  readHeader: (file: F) => Promise<Uint8Array>,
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
  return {
    kind: "zip",
    selection: {
      file,
      name: file.name,
      size: file.size,
    },
  };
}
