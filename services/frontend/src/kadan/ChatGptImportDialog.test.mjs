import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";
import * as chatgptImport from "./chatgptImport.ts";

const source = ts.transpileModule(
  readFileSync(new URL("./ChatGptImportDialog.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;

const settle = () => new Promise((resolve) => setImmediate(resolve));

function makeFakeZip(name = "ChatGPT Data Export.zip", size = 10_485_760, valid = true) {
  const header = valid
    ? new Uint8Array([0x50, 0x4b, 0x03, 0x04])
    : new Uint8Array([0x7b, 0x22, 0x7d, 0x0a]);
  return {
    name,
    size,
    slice(start = 0, end = 4) {
      return {
        async arrayBuffer() {
          if (start === 0 && end <= 4) return header.buffer;
          return new Uint8Array(0).buffer;
        },
      };
    },
  };
}

function makeInspection(overrides = {}) {
  return {
    upload_id: "11111111-1111-4111-8111-111111111111",
    filename: "ChatGPT Data Export.zip",
    size_bytes: 10_485_760,
    categories: {
      dot_chat: { present: true, count: 420, summary: "420 messages", details: {} },
      regular_chat: { present: true, count: 85, summary: "85 chats", details: {} },
      spaces_pages: { present: true, count: 14, summary: "14 pages", details: {} },
      images_library: { present: true, count: 60, summary: "60 files", details: {} },
      sites: { present: true, count: 2, summary: "2 sites", details: {} },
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
    selected_categories: ["dot_chat", "regular_chat", "spaces_pages", "images_library", "sites"],
    selected_dot_room_id: "room-dot",
    staged_zip_path: "/tmp/staged.zip",
    source_filename: "ChatGPT Data Export.zip",
    progress: {
      phase: "importing",
      current_category: "regular_chat",
      categories: {
        dot_chat: {
          status: "completed",
          total_items: 420,
          processed_items: 420,
          imported_items: 420,
          skipped_items: 0,
          failed_items: 0,
          memory_total: 40,
          memory_processed: 40,
          detail: null,
        },
        regular_chat: {
          status: "running",
          total_items: 85,
          processed_items: 40,
          imported_items: 35,
          skipped_items: 5,
          failed_items: 0,
          memory_total: 0,
          memory_processed: 0,
          detail: "40 of 85 chats",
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
        images_library: {
          status: "pending",
          total_items: 60,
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
      memory_total: 50,
      memory_processed: 20,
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

function open(props = {}, apiMocks = {}) {
  const slots = [];
  const effects = [];
  const timers = [];
  const clearedTimers = new Set();
  let nextTimerId = 1;
  let cursor = 0;
  let tree;

  const react = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === "function" ? initial() : initial;
      return [
        slots[index],
        (value) => {
          slots[index] = typeof value === "function" ? value(slots[index]) : value;
        },
      ];
    },
    useRef(initial) {
      const index = cursor++;
      return (slots[index] ??= { current: initial });
    },
    useEffect(effect, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!dependencies || !previous || dependencies.some((value, i) => value !== previous.dependencies[i])) {
        const slot = (slots[index] = { dependencies });
        effects.push(() => {
          previous?.cleanup?.();
          slot.cleanup = effect();
        });
      }
    },
  };

  const jsx = (type, p) => (typeof type === "function" ? type(p) : { type, props: p });
  const iconProxy = new Proxy({}, { get: (_, name) => String(name) });

  const chatgptImportModule = {
    ...chatgptImport,
    findActiveChatGptImportJob: apiMocks.findActiveChatGptImportJob ?? (async () => null),
    uploadAndInspectChatGptExport:
      apiMocks.uploadAndInspectChatGptExport ?? (async () => makeInspection()),
    discardStagedChatGptExport: apiMocks.discardStagedChatGptExport ?? (async () => undefined),
    startChatGptImportJob: apiMocks.startChatGptImportJob ?? (async () => makeJob()),
    getChatGptImportJob: apiMocks.getChatGptImportJob ?? (async () => makeJob()),
  };

  const modules = {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": iconProxy,
    "./chatgptImport": chatgptImportModule,
    "./Dialog": { default: "Dialog" },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./ui": { Button: "Button", Notice: "Notice", StatusPill: "StatusPill" },
  };

  const exports = {};
  runInNewContext(source, {
    exports,
    require: (name) => {
      assert.ok(name in modules, `Unexpected require(${name})`);
      return modules[name];
    },
    AbortController,
    setTimeout(fn, delay) {
      const id = nextTimerId++;
      timers.push({ id, fn, delay });
      return id;
    },
    clearTimeout(id) {
      clearedTimers.add(id);
    },
  });

  const renderProps = { agentKey: "mi", agentName: "Mi", onClose() {}, ...props };

  function render() {
    cursor = 0;
    tree = exports.default(renderProps);
    effects.splice(0).forEach((effect) => effect());
  }

  function unmount() {
    for (const slot of slots) {
      if (slot && typeof slot === "object" && typeof slot.cleanup === "function") {
        slot.cleanup();
      }
    }
  }

  function elements(node = tree) {
    if (!node || typeof node !== "object") return [];
    return [
      node,
      ...[node.props?.children].flat(Infinity).flatMap((child) => elements(child ?? null)),
    ];
  }

  function text(node) {
    if (typeof node === "string" || typeof node === "number") return String(node);
    if (!node || typeof node !== "object") return "";
    return [node.props?.children].flat(Infinity).map(text).join("");
  }

  async function flushNextTimer() {
    const next = timers.find((t) => !clearedTimers.has(t.id) && !t.ran);
    assert.ok(next, "Expected a scheduled poll timer");
    next.ran = true;
    next.fn();
    await settle();
    render();
  }

  render();
  return {
    render,
    unmount,
    elements,
    find: (predicate) => elements().find(predicate),
    findAll: (predicate) => elements().filter(predicate),
    button: (label) =>
      elements().find(
        (node) => (node.type === "Button" || node.type === "button") && text(node).includes(label),
      ),
    text,
    timers,
    flushNextTimer,
  };
}

test("ChatGptImportDialog opens with a .zip file input and hides checkboxes until a zip is uploaded and inspected", () => {
  const view = open();
  const dialog = view.find((node) => node.type === "Dialog");
  assert.equal(dialog.props.title, "Import from ChatGPT");
  const input = view.find((node) => node.type === "input" && node.props.type === "file");
  assert.ok(input);
  assert.match(input.props.accept, /\.zip/);
  assert.equal(
    view.findAll((node) => node.type === "input" && node.props.type === "checkbox").length,
    0,
  );
  const submit = view.find((node) => node.type === "Button" && node.props.type === "submit");
  assert.equal(submit.props.disabled, true);
});

test("ChatGptImportDialog streams upload progress, inspects archive, auto-selects a single Dot room, and starts the job", async () => {
  let resolveUpload;
  let capturedProgress;
  const startedRequests = [];
  const view = open(
    {},
    {
      uploadAndInspectChatGptExport: async (_key, _file, opts) => {
        capturedProgress = opts.onProgress;
        return new Promise((resolve) => {
          resolveUpload = resolve;
        });
      },
      startChatGptImportJob: async (key, req) => {
        startedRequests.push({ key, req });
        return makeJob({
          selected_categories: req.selected_categories,
          selected_dot_room_id: req.selected_dot_room_id ?? null,
        });
      },
    },
  );

  const input = view.find((node) => node.type === "input" && node.props.type === "file");
  input.props.onChange({
    target: { files: [makeFakeZip("ChatGPT Data Export.zip", 10_485_760, true)], value: "" },
  });
  await settle();
  view.render();

  // Live upload progress bar is shown while streaming.
  capturedProgress({ phase: "uploading", loaded: 5_242_880, total: 10_485_760, percent: 50 });
  view.render();
  assert.match(view.text(view.find((n) => n.props?.className === "chatgpt-import-upload-status")), /Uploading export….*50%/);

  capturedProgress({ phase: "inspecting", loaded: 10_485_760, total: 10_485_760, percent: 100 });
  view.render();
  assert.match(view.text(view.find((n) => n.props?.className === "chatgpt-import-upload-status")), /Inspecting your export…/);

  // Complete inspection with 1 Dot room (no multi-room picker shown).
  resolveUpload(makeInspection());
  await settle();
  view.render();

  assert.equal(view.findAll((n) => n.type === "input" && n.props.type === "radio").length, 0);
  const checkboxes = view.findAll((n) => n.type === "input" && n.props.type === "checkbox");
  assert.equal(checkboxes.length, 5);
  const badges = view
    .findAll((n) => n.props?.className?.includes("chatgpt-import-badge"))
    .map(view.text);
  assert.deepEqual(badges, ["420 messages", "85 chats", "14 pages", "60 files", "2 sites"]);

  // Uncheck Sites before starting.
  checkboxes[4].props.onChange();
  view.render();

  const submit = view.find((n) => n.type === "Button" && n.props.type === "submit");
  assert.equal(submit.props.disabled, false);

  view.find((n) => n.type === "form").props.onSubmit({ preventDefault() {} });
  await settle();
  view.render();

  assert.equal(startedRequests.length, 1);
  assert.equal(startedRequests[0].key, "mi");
  assert.equal(startedRequests[0].req.upload_id, "11111111-1111-4111-8111-111111111111");
  assert.deepEqual(startedRequests[0].req.selected_categories, [
    "dot_chat",
    "regular_chat",
    "spaces_pages",
    "images_library",
  ]);
  assert.equal(startedRequests[0].req.selected_dot_room_id, "room-dot");
  // Dialog transitions immediately into the live progress view.
  assert.equal(view.find((n) => n.type === "Dialog").props.title, "Importing from ChatGPT");
  view.unmount();
});

test("ChatGptImportDialog shows the multi-room Dot picker when >1 room exists and enforces selection", async () => {
  const startedRequests = [];
  const multiRoomInspection = makeInspection({
    requires_dot_room_picker: true,
    categories: {
      ...makeInspection().categories,
      dot_chat: { present: true, count: 2, summary: "2 rooms", details: {} },
    },
    dot_rooms: [
      {
        room_id: "room-alpha",
        title: "Dot & Me",
        message_count: 812,
        preview: "Good morning! Here is your plan.",
        updated_at: "2026-12-01T10:00:00Z",
        participant_count: 2,
      },
      {
        room_id: "room-beta",
        title: "Weekend Trip",
        message_count: 45,
        preview: "Who booked the cabin?",
        updated_at: "2026-11-20T10:00:00Z",
        participant_count: 5,
      },
    ],
  });

  const view = open(
    {},
    {
      uploadAndInspectChatGptExport: async () => multiRoomInspection,
      startChatGptImportJob: async (_key, req) => {
        startedRequests.push(req);
        return makeJob({ selected_dot_room_id: req.selected_dot_room_id ?? null });
      },
    },
  );

  const input = view.find((n) => n.type === "input" && n.props.type === "file");
  input.props.onChange({ target: { files: [makeFakeZip()], value: "" } });
  await settle();
  view.render();

  const radios = view.findAll((n) => n.type === "input" && n.props.type === "radio");
  assert.equal(radios.length, 2);
  const picker = view.find((n) => n.props?.className?.includes("chatgpt-import-rooms"));
  assert.match(view.text(picker), /Which room is your Dot chat\?/);
  assert.match(view.text(picker), /other multi-person group chats will be skipped/i);
  assert.match(view.text(picker), /Dot & Me/);
  assert.match(view.text(picker), /812 messages/);
  assert.match(view.text(picker), /Good morning! Here is your plan\./);

  // Start import is disabled until a Dot room is selected.
  assert.equal(view.find((n) => n.type === "Button" && n.props.type === "submit").props.disabled, true);

  // Unchecking Dot Chat hides the room picker and re-enables Start import.
  const dotCheckbox = view.findAll((n) => n.type === "input" && n.props.type === "checkbox")[0];
  dotCheckbox.props.onChange();
  view.render();
  assert.equal(view.findAll((n) => n.type === "input" && n.props.type === "radio").length, 0);
  assert.equal(view.find((n) => n.type === "Button" && n.props.type === "submit").props.disabled, false);

  // Re-check Dot Chat and pick the first room.
  view.findAll((n) => n.type === "input" && n.props.type === "checkbox")[0].props.onChange();
  view.render();
  view.findAll((n) => n.type === "input" && n.props.type === "radio")[0].props.onChange();
  view.render();

  assert.equal(view.find((n) => n.type === "Button" && n.props.type === "submit").props.disabled, false);
  view.find((n) => n.type === "form").props.onSubmit({ preventDefault() {} });
  await settle();
  view.render();

  assert.equal(startedRequests.length, 1);
  assert.equal(startedRequests[0].selected_dot_room_id, "room-alpha");
  view.unmount();
});

test("ChatGptImportDialog polls live progress without any Cancel or Pause button and transitions to monthly re-import summary with handoffs", async () => {
  const pollResponses = [
    makeJob({
      status: "running",
      progress: {
        ...makeJob().progress,
        phase: "learning_memories",
        memory_total: 50,
        memory_processed: 35,
        message: "Learning memories from your chats…",
      },
    }),
    makeJob({
      status: "completed",
      summary: {
        imported_count: 19,
        skipped_count: 142,
        failed_count: 0,
        memories_learned: 12,
        categories: {
          dot_chat: { imported: 5, skipped: 40, failed: 0, memories_learned: 8 },
          regular_chat: { imported: 8, skipped: 77, failed: 0, memories_learned: 4 },
          spaces_pages: { imported: 4, skipped: 10, failed: 0, memories_learned: 0 },
          images_library: { imported: 1, skipped: 14, failed: 0, memories_learned: 0 },
          sites: { imported: 1, skipped: 1, failed: 0, memories_learned: 0 },
        },
        warnings: ["One legacy canvas note had an empty body."],
        errors: [],
        unresolved_assets: ["file_abc123.png", "file_def456.pdf"],
        headline: null,
      },
    }),
  ];
  const navigated = [];
  let closed = 0;

  const view = open(
    {
      initialJob: makeJob({ status: "running" }),
      onClose: () => {
        closed += 1;
      },
      onOpenChats: () => navigated.push("chats"),
      onOpenSpace: () => navigated.push("space"),
      onOpenSites: () => navigated.push("sites"),
    },
    {
      getChatGptImportJob: async () => pollResponses.shift(),
    },
  );

  // Verify NO Cancel or Pause button exists while running.
  const runningButtons = view.findAll((n) => n.type === "Button" || n.type === "button").map(view.text);
  assert.equal(
    runningButtons.some((label) => /cancel|pause|stop/i.test(label)),
    false,
    `Unexpected cancel/pause button in ${JSON.stringify(runningButtons)}`,
  );
  assert.ok(view.button("Close"));

  // First poll updates to memory-learning progress.
  await view.flushNextTimer();
  assert.equal(view.find((n) => n.type === "StatusPill").props.children, "Learning memories…");
  assert.match(view.text(view.find((n) => n.props?.className === "chatgpt-import-memory-card")), /35 of 50/);

  // Second poll finishes the job and renders the completion summary.
  await view.flushNextTimer();
  assert.equal(view.find((n) => n.type === "Dialog").props.title, "Import complete");

  const statsText = view.text(view.find((n) => n.props?.className === "chatgpt-import-stats"));
  assert.match(statsText, /19.*Newly imported/);
  assert.match(statsText, /142.*Already imported/);
  assert.match(statsText, /12.*Memories learned/);

  // Missing/unexported assets and warnings are shown in plain language.
  const warningNotice = view.find((n) => n.type === "Notice" && n.props.tone === "warning");
  assert.ok(warningNotice);
  assert.match(view.text(warningNotice), /2 files or images/);
  assert.match(view.text(warningNotice), /One legacy canvas note had an empty body\./);

  // Direct native destination handoffs close the dialog and navigate straight in Kadan.
  view.button("Open Chats").props.onClick();
  view.button("Open Space").props.onClick();
  view.button("Open Sites").props.onClick();
  assert.deepEqual(navigated, ["chats", "space", "sites"]);
  assert.equal(closed, 3);
  view.unmount();
});

test("ChatGptImportDialog automatically detects and resumes an already-running job when reopened", async () => {
  const reportedJobs = [];
  const running = makeJob({
    status: "running",
    progress: { ...makeJob().progress, message: "Resumed from background…" },
  });
  const view = open(
    { onJobChange: (job) => reportedJobs.push(job) },
    { findActiveChatGptImportJob: async () => running },
  );

  await settle();
  view.render();

  assert.equal(view.find((n) => n.type === "Dialog").props.title, "Importing from ChatGPT");
  assert.match(view.text(view.find((n) => n.props?.className === "chatgpt-import-status-message")), /Resumed from background/);
  assert.equal(reportedJobs[0].id, running.id);
  view.unmount();
});

test("ChatGptImportDialog shows a plain-language ProblemMessage when a job fails", () => {
  const failedJob = makeJob({
    status: "failed",
    error: "The export archive was damaged while reading conversations-001.json.",
    summary: { ...makeJob().summary, imported_count: 15 },
  });
  const view = open({ initialJob: failedJob });
  assert.equal(view.find((n) => n.type === "Dialog").props.title, "Import couldn't finish");
  const problem = view.find((n) => n.type === "ProblemMessage");
  assert.equal(problem.props.error.message, "The ChatGPT import stopped before it finished.");
  assert.match(problem.props.error.detail, /conversations-001\.json/);
  assert.match(view.text(view.find((n) => n.type === "Notice")), /15 items were already saved safely/);
});

test("ChatGptImportDialog rejects non-zip drops locally without uploading and discards unstarted uploads on close", async () => {
  let uploadCalls = 0;
  const discarded = [];
  const view = open(
    {},
    {
      uploadAndInspectChatGptExport: async () => {
        uploadCalls += 1;
        return makeInspection();
      },
      discardStagedChatGptExport: async (key, uploadId) => {
        discarded.push([key, uploadId]);
      },
    },
  );

  const dropzone = view.find((n) => n.props?.className?.includes("chatgpt-import-drop"));
  dropzone.props.onDrop({
    preventDefault() {},
    dataTransfer: { files: [makeFakeZip("conversations.json", 1200, false)] },
  });
  await settle();
  view.render();

  assert.equal(uploadCalls, 0);
  assert.equal(
    view.find((n) => n.type === "ProblemMessage").props.error.message,
    chatgptImport.NOT_A_CHATGPT_ZIP,
  );

  // Now upload a valid zip, then close before starting — staged upload is cleaned up.
  dropzone.props.onDrop({
    preventDefault() {},
    dataTransfer: { files: [makeFakeZip("export.zip", 1024, true)] },
  });
  await settle();
  view.render();

  view.button("Close").props.onClick();
  assert.deepEqual(discarded, [["mi", "11111111-1111-4111-8111-111111111111"]]);
});
