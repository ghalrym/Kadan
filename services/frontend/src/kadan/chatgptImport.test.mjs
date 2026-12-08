import assert from "node:assert/strict";
import { test } from "node:test";
import { ApiError, setAgentApiTarget } from "./api.ts";
import {
  CHATGPT_IMPORT_CATEGORIES,
  NOT_A_CHATGPT_ZIP,
  computeOverallImportPercent,
  defaultDotRoomId,
  defaultSelectedCategories,
  discardStagedChatGptExport,
  findActiveChatGptImportJob,
  formatCategoryProgressLine,
  formatCategorySummaryLine,
  formatExportSize,
  formatImportCompletionHeadline,
  formatImportPhaseLabel,
  formatUnresolvedAssetsWarning,
  getChatGptImportJob,
  hasZipSignature,
  importDestinationsForJob,
  inspectionToImportSummary,
  listChatGptImportJobs,
  listZipEntriesFromSlice,
  needsDotRoomChoice,
  startChatGptImportJob,
  summarizeChatGptZipEntries,
  uploadAndInspectChatGptExport,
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

function makeInspection(overrides = {}) {
  return {
    upload_id: "11111111-1111-4111-8111-111111111111",
    filename: "ChatGPT Export.zip",
    size_bytes: 50_000_000,
    categories: {
      dot_chat: { present: true, count: 420, summary: "420 messages", details: {} },
      regular_chat: { present: true, count: 85, summary: "85 chats", details: {} },
      spaces_pages: { present: true, count: 14, summary: "14 pages", details: {} },
      images_library: { present: true, count: 60, summary: "60 files", details: {} },
      sites: { present: false, count: 0, summary: null, details: {} },
    },
    dot_rooms: [
      {
        room_id: "room-dot",
        title: "Dot",
        message_count: 420,
        preview: "Morning check-in",
        updated_at: "2026-12-01T10:00:00Z",
        participant_count: 2,
      },
    ],
    requires_dot_room_picker: false,
    warnings: [],
    ...overrides,
  };
}

function makeJob(overrides = {}) {
  return {
    id: "22222222-2222-4222-8222-222222222222",
    agent_key: "mi",
    status: "running",
    selected_categories: ["dot_chat", "regular_chat", "spaces_pages", "sites"],
    selected_dot_room_id: "room-dot",
    staged_zip_path: "/tmp/staged.zip",
    source_filename: "ChatGPT Export.zip",
    progress: {
      phase: "importing",
      current_category: "regular_chat",
      categories: {
        dot_chat: {
          status: "completed",
          total_items: 420,
          processed_items: 420,
          imported_items: 400,
          skipped_items: 20,
          failed_items: 0,
          memory_total: 0,
          memory_processed: 0,
          detail: null,
        },
        regular_chat: {
          status: "running",
          total_items: 100,
          processed_items: 50,
          imported_items: 40,
          skipped_items: 10,
          failed_items: 0,
          memory_total: 0,
          memory_processed: 0,
          detail: null,
        },
        spaces_pages: {
          status: "pending",
          total_items: 14,
          processed_items: 0,
          imported_items: 0,
          skipped_items: 0,
          failed_items: 0,
          memory_total: 0,
          memory_processed: 0,
          detail: null,
        },
        sites: {
          status: "pending",
          total_items: 2,
          processed_items: 0,
          imported_items: 0,
          skipped_items: 0,
          failed_items: 0,
          memory_total: 0,
          memory_processed: 0,
          detail: null,
        },
      },
      memory_total: 0,
      memory_processed: 0,
      message: "Importing Regular Chat…",
    },
    checkpoint: {},
    summary: {
      imported_count: 0,
      skipped_count: 0,
      failed_count: 0,
      memories_learned: 0,
      categories: {},
      warnings: [],
      errors: [],
      unresolved_assets: [],
      headline: null,
    },
    error: null,
    version: 2,
    created_at: "2026-12-07T10:00:00Z",
    updated_at: "2026-12-07T10:01:00Z",
    completed_at: null,
    ...overrides,
  };
}

test("uploadAndInspectChatGptExport streams FormData over XMLHttpRequest with live progress and inspecting transition", async () => {
  const prevXhr = globalThis.XMLHttpRequest;
  const prevFormData = globalThis.FormData;
  setAgentApiTarget({ kind: "default" });

  const appended = [];
  class FakeFormData {
    append(k, v, name) {
      appended.push([k, v, name]);
    }
  }
  const inspection = makeInspection();
  const opened = [];
  class FakeXHR {
    constructor() {
      this.upload = {};
      this.status = 0;
      this.statusText = "";
      this.responseText = "";
    }
    open(method, url) {
      opened.push([method, url]);
    }
    send() {
      queueMicrotask(() => {
        this.upload.onprogress?.({ lengthComputable: true, loaded: 25_000_000, total: 50_000_000 });
        this.upload.onload?.();
        this.status = 201;
        this.responseText = JSON.stringify(inspection);
        this.onload?.();
      });
    }
    abort() {}
  }

  globalThis.FormData = FakeFormData;
  globalThis.XMLHttpRequest = FakeXHR;
  try {
    const progressEvents = [];
    const file = { name: "ChatGPT Export.zip", size: 50_000_000 };
    const result = await uploadAndInspectChatGptExport("mi", file, {
      onProgress: (p) => progressEvents.push(p),
    });

    assert.deepEqual(opened, [["POST", "/kadan/api/agents/mi/chatgpt-imports/uploads"]]);
    assert.equal(appended[0][0], "file");
    assert.equal(appended[0][2], "ChatGPT Export.zip");
    assert.equal(result.upload_id, inspection.upload_id);
    assert.equal(progressEvents[0].phase, "uploading");
    assert.equal(progressEvents[0].percent, 0);
    assert.equal(progressEvents[1].phase, "uploading");
    assert.equal(progressEvents[1].percent, 50);
    assert.equal(progressEvents.at(-1).phase, "inspecting");
    assert.equal(progressEvents.at(-1).percent, 100);
  } finally {
    globalThis.XMLHttpRequest = prevXhr;
    globalThis.FormData = prevFormData;
  }
});

test("uploadAndInspectChatGptExport surfaces ApiError on server error and aborts cleanly via AbortSignal", async () => {
  const prevXhr = globalThis.XMLHttpRequest;
  const prevFormData = globalThis.FormData;

  class FakeFormData {
    append() {}
  }

  let aborted = false;
  let mode = "error";
  class FakeXHR {
    constructor() {
      this.upload = {};
      this.status = 0;
      this.statusText = "Unprocessable Entity";
      this.responseText = "";
    }
    open() {}
    send() {
      if (mode === "error") {
        queueMicrotask(() => {
          this.status = 422;
          this.responseText = JSON.stringify({
            detail: "Kadan couldn't open that zip archive.",
            code: "invalid_zip",
          });
          this.onload?.();
        });
      }
    }
    abort() {
      aborted = true;
      this.onabort?.();
    }
  }

  globalThis.FormData = FakeFormData;
  globalThis.XMLHttpRequest = FakeXHR;
  try {
    await assert.rejects(
      () => uploadAndInspectChatGptExport("mi", { name: "bad.zip", size: 100 }),
      (err) => err instanceof ApiError && err.status === 422 && err.code === "invalid_zip",
    );

    mode = "hang";
    const controller = new AbortController();
    const pending = uploadAndInspectChatGptExport("mi", { name: "big.zip", size: 1000 }, {
      signal: controller.signal,
    });
    controller.abort();
    await assert.rejects(pending, (err) => err.name === "AbortError");
    assert.equal(aborted, true);
  } finally {
    globalThis.XMLHttpRequest = prevXhr;
    globalThis.FormData = prevFormData;
  }
});

test("job API helpers call the exact Kadan API routes and findActiveChatGptImportJob returns queued/running jobs", async () => {
  const prevFetch = globalThis.fetch;
  setAgentApiTarget({ kind: "default" });
  const calls = [];
  const runningJob = makeJob({ status: "running" });
  const completedJob = makeJob({ id: "33333333-3333-4333-8333-333333333333", status: "completed" });

  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method ?? "GET", body: init.body });
    if (url.endsWith("/uploads/up-1") && init.method === "DELETE") {
      return { ok: true, status: 204 };
    }
    if (url.endsWith("/chatgpt-imports") && init.method === "POST") {
      return { ok: true, status: 201, json: async () => runningJob };
    }
    if (url.includes("/chatgpt-imports?limit=10")) {
      return { ok: true, status: 200, json: async () => [completedJob, runningJob] };
    }
    if (url.endsWith(`/chatgpt-imports/${runningJob.id}`)) {
      return { ok: true, status: 200, json: async () => runningJob };
    }
    return { ok: true, status: 200, json: async () => [runningJob] };
  };

  try {
    const started = await startChatGptImportJob("mi", {
      upload_id: "up-1",
      selected_categories: ["dot_chat", "regular_chat"],
      selected_dot_room_id: "room-dot",
    });
    assert.equal(started.id, runningJob.id);

    const fetched = await getChatGptImportJob("mi", runningJob.id);
    assert.equal(fetched.status, "running");

    const listed = await listChatGptImportJobs("mi", { status: "running", limit: 5 });
    assert.equal(listed.length, 1);

    const active = await findActiveChatGptImportJob("mi");
    assert.equal(active?.id, runningJob.id);

    await discardStagedChatGptExport("mi", "up-1");

    assert.deepEqual(
      calls.map((c) => [c.method, c.url]),
      [
        ["POST", "/kadan/api/agents/mi/chatgpt-imports"],
        ["GET", `/kadan/api/agents/mi/chatgpt-imports/${runningJob.id}`],
        ["GET", "/kadan/api/agents/mi/chatgpt-imports?status=running&limit=5"],
        ["GET", "/kadan/api/agents/mi/chatgpt-imports?limit=10"],
        ["DELETE", "/kadan/api/agents/mi/chatgpt-imports/uploads/up-1"],
      ],
    );
  } finally {
    globalThis.fetch = prevFetch;
  }
});

test("inspection, Dot room picker, progress, and monthly re-import summary helpers handle single vs multi-room and skips", () => {
  const singleRoom = makeInspection();
  assert.equal(defaultDotRoomId(singleRoom), "room-dot");
  assert.equal(needsDotRoomChoice(singleRoom, ["dot_chat"], null), false);

  const multiRoom = makeInspection({
    requires_dot_room_picker: true,
    dot_rooms: [
      { room_id: "r1", title: "Dot", message_count: 420, preview: "Hi", updated_at: null, participant_count: 2 },
      { room_id: "r2", title: "Trip planning", message_count: 35, preview: "Flights", updated_at: null, participant_count: 4 },
    ],
  });
  assert.equal(defaultDotRoomId(multiRoom), null);
  assert.equal(needsDotRoomChoice(multiRoom, ["dot_chat", "regular_chat"], null), true);
  assert.equal(needsDotRoomChoice(multiRoom, ["dot_chat", "regular_chat"], "r1"), false);
  assert.equal(needsDotRoomChoice(multiRoom, ["regular_chat"], null), false);

  const summary = inspectionToImportSummary(singleRoom);
  assert.equal(summary.dot_chat.summary, "420 messages");
  assert.equal(summary.sites.present, false);

  const running = makeJob();
  assert.equal(formatImportPhaseLabel(running), "Importing…");
  assert.equal(computeOverallImportPercent(running), 38); // (1 + 0.5 + 0 + 0) / 4 = 37.5 -> 38

  const learning = makeJob({
    progress: {
      ...running.progress,
      phase: "learning_memories",
      memory_total: 10,
      memory_processed: 5,
    },
  });
  assert.equal(formatImportPhaseLabel(learning), "Learning memories…");
  assert.equal(computeOverallImportPercent(learning), 40); // (1 + 0.5 + 0 + 0 + 0.5) / 5 = 40

  assert.equal(formatCategoryProgressLine(running.progress.categories.dot_chat), "400 new · 20 already imported");
  assert.equal(formatCategoryProgressLine(running.progress.categories.regular_chat), "50 of 100");
  assert.equal(formatCategoryProgressLine(running.progress.categories.spaces_pages), "Waiting · 14 items");

  const reimportDone = makeJob({
    status: "completed",
    summary: {
      imported_count: 12,
      skipped_count: 140,
      failed_count: 0,
      memories_learned: 9,
      categories: {
        regular_chat: { imported: 12, skipped: 140, failed: 0, memories_learned: 9 },
      },
      warnings: [],
      errors: [],
      unresolved_assets: ["img_missing_1.png", "doc_missing_2.pdf"],
      headline: null,
    },
  });
  assert.equal(
    formatImportCompletionHeadline(reimportDone, "Mi"),
    "Imported 12 new items into Mi (140 items already imported).",
  );
  assert.equal(
    formatCategorySummaryLine(reimportDone.summary.categories.regular_chat),
    "12 new · 140 already imported · 9 memories learned",
  );
  assert.match(
    formatUnresolvedAssetsWarning(reimportDone.summary.unresolved_assets),
    /2 files or images.*wasn't included|weren't included/i,
  );
  assert.deepEqual(importDestinationsForJob(reimportDone), {
    chats: true,
    space: true,
    sites: true,
  });
});
