import assert from "node:assert/strict";
import { test } from "node:test";
import {
  CHATGPT_IMPORT_CATEGORIES,
  NOT_A_CHATGPT_ZIP,
  defaultSelectedCategories,
  formatExportSize,
  hasZipSignature,
  listZipEntriesFromSlice,
  summarizeChatGptZipEntries,
  validateChatGptExportZip,
} from "./chatgptImport.ts";

const ZIP_HEADER = new Uint8Array([0x50, 0x4b, 0x03, 0x04]);

/** Build a minimal valid uncompressed ZIP buffer containing empty entries with the given names. */
function buildMinimalZip(names) {
  const encoder = new TextEncoder();
  const localParts = [];
  const cdParts = [];
  let offset = 0;

  for (const name of names) {
    const nameBytes = encoder.encode(name);
    const local = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(26, nameBytes.length, true);
    local.set(nameBytes, 30);
    localParts.push(local);

    const cd = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(cd.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint32(42, offset, true);
    cd.set(nameBytes, 46);
    cdParts.push(cd);

    offset += local.length;
  }

  const cdOffset = offset;
  const cdSize = cdParts.reduce((sum, part) => sum + part.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, names.length, true);
  ev.setUint16(10, names.length, true);
  ev.setUint32(12, cdSize, true);
  ev.setUint32(16, cdOffset, true);

  const total = cdOffset + cdSize + eocd.length;
  const out = new Uint8Array(total);
  let pos = 0;
  for (const part of [...localParts, ...cdParts, eocd]) {
    out.set(part, pos);
    pos += part.length;
  }
  return out;
}

test("hasZipSignature recognizes standard ZIP signatures and rejects others", () => {
  assert.equal(hasZipSignature(new Uint8Array([0x50, 0x4b, 0x03, 0x04])), true);
  assert.equal(hasZipSignature(new Uint8Array([0x50, 0x4b, 0x05, 0x06])), true);
  assert.equal(hasZipSignature(new Uint8Array([0x50, 0x4b, 0x07, 0x08])), true);
  assert.equal(hasZipSignature(new Uint8Array([0x50, 0x4b, 0x03])), false);
  assert.equal(hasZipSignature(new Uint8Array([0x7b, 0x22, 0x61, 0x22])), false);
});

test("formatExportSize formats byte sizes cleanly", () => {
  assert.equal(formatExportSize(0), "0 B");
  assert.equal(formatExportSize(512), "512 B");
  assert.equal(formatExportSize(1536), "1.5 KB");
  assert.equal(formatExportSize(42.8 * 1024 * 1024), "42.8 MB");
  assert.equal(formatExportSize(250 * 1024 * 1024), "250 MB");
  assert.equal(formatExportSize(1.5 * 1024 * 1024 * 1024), "1.5 GB");
});

test("summarizeChatGptZipEntries detects all five import categories even inside a wrapper folder", () => {
  const summary = summarizeChatGptZipEntries([
    "ChatGPT Data Export/group_chats.json",
    "ChatGPT Data Export/conversations-000.json",
    "ChatGPT Data Export/conversations-001.json",
    "ChatGPT Data Export/spaces/space_1/metadata.json",
    "ChatGPT Data Export/pages/page_a/metadata.json",
    "ChatGPT Data Export/pages/page_a/content/current.json",
    "ChatGPT Data Export/pages/page_b/metadata.json",
    "ChatGPT Data Export/library_files.json",
    "ChatGPT Data Export/file_001.dat",
    "ChatGPT Data Export/file_002.dat",
    "ChatGPT Data Export/sites/site_1/project.json",
    "ChatGPT Data Export/sites/site_1/repository-0001.bundle",
  ]);
  assert.deepEqual(summary, {
    dot_chat: { present: true, summary: "Found" },
    regular_chat: { present: true, summary: "Found" },
    spaces_pages: { present: true, summary: "2 pages" },
    images_library: { present: true, summary: "2 files" },
    sites: { present: true, summary: "1 site" },
  });
});

test("defaultSelectedCategories checks only detected categories when archive contents are known", () => {
  const summary = summarizeChatGptZipEntries([
    "conversations.json",
    "file_001.dat",
  ]);
  assert.deepEqual(defaultSelectedCategories(summary), ["regular_chat", "images_library"]);
});

test("listZipEntriesFromSlice reads entry paths from the Central Directory slice", async () => {
  const zipBytes = buildMinimalZip([
    "group_chats.json",
    "conversations-000.json",
    "pages/page_1/metadata.json",
    "sites/app_1/project.json",
  ]);
  const entries = await listZipEntriesFromSlice(
    zipBytes.length,
    async (start, end) => zipBytes.subarray(start, end),
  );
  assert.deepEqual(entries, [
    "group_chats.json",
    "conversations-000.json",
    "pages/page_1/metadata.json",
    "sites/app_1/project.json",
  ]);
});

test("validateChatGptExportZip accepts a valid non-empty .zip archive and summarizes entries", async () => {
  const zipBytes = buildMinimalZip(["group_chats.json", "file_1.dat"]);
  const file = { name: "ChatGPT Data Export.zip", size: zipBytes.length };
  const result = await validateChatGptExportZip(
    [file],
    async () => zipBytes.subarray(0, 4),
    async (_f, start, end) => zipBytes.subarray(start, end),
  );
  assert.equal(result.kind, "zip");
  assert.equal(result.selection.summary.dot_chat.present, true);
  assert.equal(result.selection.summary.images_library.present, true);
  assert.equal(result.selection.summary.sites.present, false);
});

test("validateChatGptExportZip rejects multiple files, non-zip extensions, empty files, and bad headers", async () => {
  const multi = await validateChatGptExportZip(
    [{ name: "a.zip", size: 10 }, { name: "b.zip", size: 10 }],
    async () => ZIP_HEADER,
  );
  assert.equal(multi.kind, "error");
  assert.match(multi.message, /one \.zip file/i);

  const nonZip = await validateChatGptExportZip(
    [{ name: "group_chats.json", size: 500 }],
    async () => ZIP_HEADER,
  );
  assert.equal(nonZip.kind, "error");
  assert.equal(nonZip.message, NOT_A_CHATGPT_ZIP);

  const empty = await validateChatGptExportZip(
    [{ name: "empty.zip", size: 0 }],
    async () => ZIP_HEADER,
  );
  assert.equal(empty.kind, "error");
  assert.match(empty.message, /empty/i);

  const corrupt = await validateChatGptExportZip(
    [{ name: "fake.zip", size: 2048 }],
    async () => new Uint8Array([0x00, 0x01, 0x02, 0x03]),
  );
  assert.equal(corrupt.kind, "error");
  assert.match(corrupt.message, /valid zip/i);
});

test("CHATGPT_IMPORT_CATEGORIES lists all five expected import options in order", () => {
  assert.deepEqual(
    CHATGPT_IMPORT_CATEGORIES.map((c) => c.label),
    ["Dot Chat", "Regular Chat", "Space", "Images & library files", "Sites"],
  );
  const spaceCategory = CHATGPT_IMPORT_CATEGORIES.find((c) => c.id === "spaces_pages");
  assert.match(spaceCategory.description, /spaces, pages, and slide decks.*Kadan Space/i);
});
