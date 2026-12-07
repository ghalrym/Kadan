import assert from "node:assert/strict";
import { test } from "node:test";
import {
  NOT_A_CHATGPT_ZIP,
  formatExportSize,
  hasZipSignature,
  validateChatGptExportZip,
} from "./chatgptImport.ts";

const ZIP_HEADER = new Uint8Array([0x50, 0x4b, 0x03, 0x04]);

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

test("validateChatGptExportZip accepts a valid non-empty .zip archive", async () => {
  const file = { name: "ChatGPT Data Export.zip", size: 12_345_678 };
  const result = await validateChatGptExportZip([file], async () => ZIP_HEADER);
  assert.deepEqual(result, {
    kind: "zip",
    selection: { file, name: "ChatGPT Data Export.zip", size: 12_345_678 },
  });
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
