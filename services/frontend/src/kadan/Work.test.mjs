import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

function loadTs(filename, mocks) {
  const source = ts.transpileModule(
    readFileSync(new URL(filename, import.meta.url), "utf8"),
    { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
  ).outputText;
  const exports = {};
  runInNewContext(source, {
    exports,
    require: name => {
      assert.ok(name in mocks, `Unexpected require(${name}) in ${filename}`);
      return mocks[name];
    },
  });
  return exports;
}

const work = loadTs("./work.ts", {
  "./api": { api: async () => null },
});

function elements(node) {
  if (!node || typeof node !== "object") return [];
  return [node, ...[node.props?.children, node.props?.actions, node.props?.action, node.props?.problem, node.props?.notices, node.props?.status, node.props?.context, node.props?.footer, node.props?.tools, node.props?.hint].flat(Infinity).flatMap(child => elements(child ?? null))];
}

const plain = value => JSON.parse(JSON.stringify(value));

function textOf(node) {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  return [node.props?.children, node.props?.actions, node.props?.action, node.props?.problem, node.props?.notices, node.props?.status, node.props?.context, node.props?.footer, node.props?.tools, node.props?.hint].flat(Infinity).map(textOf).join("");
}

test("groupThreadsByBucket filters settled threads by search query and preserves all four buckets", () => {
  const threads = [
    { id: "1", title: "Alpha", harness: "codex", bucket: "default" },
    { id: "2", title: "Beta", harness: "claude", bucket: "working" },
    { id: "3", title: "Gamma", harness: "grok", bucket: "snoozed" },
    { id: "4", title: "Delta migration", harness: "codex", bucket: "settled" },
    { id: "5", title: "Epsilon UI", harness: "antigravity", bucket: "settled" },
  ];
  const grouped = work.groupThreadsByBucket(threads, "delta");
  assert.deepEqual(Array.from(grouped.default, t => t.id), ["1"]);
  assert.deepEqual(Array.from(grouped.working, t => t.id), ["2"]);
  assert.deepEqual(Array.from(grouped.snoozed, t => t.id), ["3"]);
  assert.deepEqual(Array.from(grouped.settled, t => t.id), ["4"]);
});

test("parseWorkHash extracts valid #work/<id> thread identifiers", () => {
  assert.equal(work.parseWorkHash("#work/12345678-1234-1234-1234-1234567890ab"), "12345678-1234-1234-1234-1234567890ab");
  assert.equal(work.parseWorkHash("#other"), null);
  assert.equal(work.parseWorkHash(""), null);
});

test("WorkThreadView renders streamed activity, inline approval card, and active steer/queue/stop controls", () => {
  const jsx = (type, props) => ({ type, props });
  const detail = {
    thread: {
      id: "thr-1",
      project_id: "proj-1",
      title: "Fix API timeout",
      harness: "codex",
      model: "gpt-5.3-codex",
      run_status: "waiting",
      bucket: "default",
      snoozed_until: null,
      pending_requests: [
        {
          id: "req-1",
          kind: "approval",
          title: "Allow pytest?",
          prompt: "Run pytest in the project folder?",
          options: [],
          tool_name: "bash",
          arguments: { command: "pytest" },
          status: "pending",
          response: null,
          created_at: new Date().toISOString(),
          resolved_at: null,
        },
      ],
      version: 2,
    },
    project: { id: "proj-1", title: "Kadan", root_path: "/repo", version: 1 },
    runs: [],
    activity: [
      { id: "a1", kind: "user_message", text: "Fix timeout", data: {} },
      { id: "a2", kind: "assistant_message", text: "Checking request timeout settings.", data: {} },
      { id: "a3", kind: "file_change", text: "", data: { file_path: "services/api.py", change_type: "modified" } },
    ],
  };
  const harnesses = [
    {
      id: "codex",
      display_name: "Codex",
      installed: true,
      supports_steer: true,
      default_model: "gpt-5.3-codex",
      models: [{ id: "gpt-5.3-codex", label: "GPT-5.3 Codex" }],
      auth: { status: "ready" },
    },
  ];
  // State order: detail, harnesses, projects, selectedProjectId, selectedModelKey, loading, busy, error, draft, snoozeOpen, customSnooze, confirmDelete, attachedImages, folderDialogOpen
  const states = [detail, harnesses, [], "", "", false, false, "", "Also add a test", false, "", false, [], false];
  let idx = 0;

  const WorkThreadView = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
    "./work": work,
  }).default;

  const tree = WorkThreadView({ threadId: "thr-1", onChanged() {}, onDeleted() {} });
  const nodes = elements(tree);
  const fullText = textOf(tree);

  assert.ok(fullText.includes("Fix API timeout"));
  assert.ok(fullText.includes("Kadan"));
  assert.equal(typeof nodes.find(n => n.type === "ChatComposer").props.onStop, "function");
  const menu = nodes.find(n => n.type === "ChatComposer").props.more;
  assert.deepEqual(plain(menu.map(item => item.label)), [
    "Send now",
    "Send after this step",
  ]);
  assert.ok(!fullText.includes("Steer"));
  assert.ok(!fullText.includes("Queue"));
  // The header has one "Task options" menu and no other buttons.
  const header = nodes.find(n => n.type === "header");
  const headerButtons = elements(header).filter(n => n.type === "button");
  assert.deepEqual(headerButtons.map(n => n.props["aria-label"]), ["Task options"]);
  // Folders show by name, never by path.
  assert.ok(!JSON.stringify(plain(tree)).includes("/repo"));

  const turns = nodes.filter(n => typeof n.type === "function" && n.type.name === "TurnView");
  assert.equal(turns.length, 1);
  assert.equal(turns[0].props.status, "waiting");
  const turnTree = turns[0].type(turns[0].props);
  const turnNodes = elements(turnTree);
  const progress = turnNodes.find(n => n.type === "details" && n.props.className.includes("work-progress"));
  // Settings › Coding tools › Show each step in tasks is on by default, so the steps start open.
  assert.equal(progress.props.open, true);
  assert.ok(textOf(progress).startsWith("Waiting for you · 1 step"));
  const collapsedTurn = elements(turns[0].type({ ...turns[0].props, showSteps: false }));
  const collapsed = collapsedTurn.find(n => n.type === "details" && n.props.className.includes("work-progress"));
  assert.equal(collapsed.props.open, undefined);
  // Completed turns auto-collapse their steps even when showSteps is enabled, keeping the final summary leading.
  const finishedTurn = elements(turns[0].type({ ...turns[0].props, status: "completed", showSteps: true }));
  const finishedProgress = finishedTurn.find(n => n.type === "details" && n.props.className.includes("work-progress"));
  assert.equal(finishedProgress.props.open, undefined);
  const steps = turnNodes.filter(n => typeof n.type === "function" && n.type.name === "StepRow");
  assert.deepEqual(plain(steps.map(n => n.props.step.kind)), ["message", "files"]);
  const fileStep = elements(steps[1].type(steps[1].props));
  assert.ok(textOf(fileStep.find(n => n.type === "summary")).includes("Edited api.py"));
  assert.ok(!textOf(fileStep.find(n => n.type === "summary")).includes("services/"));
  const fileDetails = fileStep.find(n => typeof n.type === "function" && n.type.name === "StepDetails");
  assert.ok(textOf(fileDetails.type(fileDetails.props)).includes("services/api.py"));

  const composer = nodes.find(n => n.type === "ChatComposer");
  assert.equal(composer.props.status, null);

  const pendingSection = nodes.find(n => typeof n.type === "function" && n.type.name === "PendingCard");
  assert.ok(pendingSection);
  assert.equal(pendingSection.props.request.id, "req-1");
  assert.equal(pendingSection.props.codingTool, "Codex");
  const pendingTree = pendingSection.type(pendingSection.props);
  const pendingText = textOf(pendingTree);
  assert.ok(pendingText.startsWith("Allow Codex to run a command?"));
  const buttons = elements(pendingTree).filter(n => n.type === "Button").map(textOf);
  assert.deepEqual(buttons, ["Allow once", "Allow for this task", "Don't allow"]);
  assert.ok(!pendingText.includes("Approve"));
  const pendingDetails = elements(pendingTree).find(n => n.type === "ProblemDetails");
  assert.ok(pendingDetails.props.detail.includes("Tool: bash"));
});

test("WorkThreadView opens directly to chat with project and model pickers when threadId is null", async () => {
  const jsx = (type, props) => ({ type, props });
  const createdCalls = [];
  const projects = [{ id: "proj-1", title: "Aidoru", root_path: "/home/andrew/Aidoru", version: 1 }];
  const harnesses = [
    {
      id: "inkling",
      display_name: "Inkling",
      installed: true,
      supports_steer: true,
      supports_images: true,
      default_model: "inkling-2-mini-abliterated-iq4-nl",
      models: [{ id: "inkling-2-mini-abliterated-iq4-nl", label: "Inkling 2 Mini" }],
      auth: { status: "ready", login_method: "local", message: "Ready on Kadan Server." },
    },
  ];
  const states = [
    null,
    harnesses,
    projects,
    "proj-1",
    "inkling::inkling-2-mini-abliterated-iq4-nl",
    false,
    false,
    "",
    "Fix the login redirect",
    false,
    "",
    false,
    [],
    false,
  ];
  let idx = 0;

  const WorkThreadView = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
    "./work": {
      ...work,
      createWorkThread: async body => {
        createdCalls.push(body);
        return { id: "thr-new" };
      },
    },
  }).default;

  const createdIds = [];
  const tree = WorkThreadView({
    threadId: null,
    onThreadCreated: id => createdIds.push(id),
    onChanged() {},
    onDeleted() {},
  });
  const nodes = elements(tree);
  const fullText = textOf(tree);

  assert.ok(fullText.includes("What would you like done?"));
  // The folder shows once, in the folder picker under the message box.
  assert.equal(fullText.includes("In Aidoru"), false);
  assert.ok(!fullText.includes("Task title"));
  const projectPicker = nodes.find(n => typeof n.type === "function" && n.type.name === "ProjectPicker");
  assert.equal(projectPicker.props.value, "proj-1");
  const modelPicker = nodes.find(n => typeof n.type === "function" && n.type.name === "ModelPicker");
  assert.equal(modelPicker.props.harnessId, "inkling");
  assert.equal(modelPicker.props.modelId, "inkling-2-mini-abliterated-iq4-nl");
  const composer = nodes.find(n => n.type === "ChatComposer");
  assert.equal(composer.props.canSend, true);
  composer.props.onSubmit();
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(createdCalls.length, 1);
  assert.equal(createdCalls[0].project_id, "proj-1");
  assert.equal(createdCalls[0].harness, "inkling");
  assert.equal(createdCalls[0].prompt, "Fix the login redirect");
  assert.equal("title" in createdCalls[0], false);
  assert.deepEqual(createdIds, ["thr-new"]);
});

test("harnessStatus words each coding tool state as the next step", () => {
  const label = (auth, installed = true) => work.harnessAuthLabel(auth, installed);
  assert.equal(label({ status: "ready", login_method: "local" }), "Ready");
  assert.equal(label({ status: "waiting", login_method: "local" }), "Downloading AI model…");
  assert.equal(label({ status: "unavailable", login_method: "local" }), "AI model needed");
  assert.equal(label({ status: "error", login_method: "local" }), "Couldn't get ready");
  assert.equal(label({ status: "unavailable", login_method: "local" }, false), "Can't connect to Kadan");
  assert.deepEqual(plain(work.harnessStatus({ status: "not_connected", login_method: "local" }, false)), {
    kind: "offline",
    label: "Not connected",
    tone: "muted",
  });
  assert.deepEqual(plain(work.harnessStatus({ status: "not_connected", login_method: "local" }, true)), {
    kind: "offline",
    label: "Not connected",
    tone: "muted",
  });
  assert.equal(
    work.describeHarnessUnavailableOnMachine({
      id: "inkling",
      display_name: "Inkling",
      installed: false,
      auth: { status: "not_connected", login_method: "local", message: "AI models are stopped." },
    }),
    "Inkling: Not connected.",
  );
  assert.equal(label({ status: "ready", login_method: "device_code" }), "Ready");
  assert.equal(label({ status: "sign_in_required", login_method: "device_code" }), "Sign in needed");
  assert.equal(label({ status: "waiting", login_method: "oauth_code" }), "Signing in…");
  assert.equal(label({ status: "error", login_method: "api_key" }), "Couldn't sign in");
  assert.equal(label({ status: "unavailable", login_method: "device_code" }), "Not installed");
  assert.equal(label({ status: "sign_in_required", login_method: "device_code" }, false), "Not installed");
  assert.equal(work.harnessStatus({ status: "sign_in_required", login_method: "api_key" }, true).kind, "sign_in");
  assert.equal(work.harnessStatus({ status: "ready", login_method: "api_key" }, true).tone, "ok");
});

function codingHarness(id, display_name, auth, installed = true) {
  return {
    id,
    display_name,
    description: "",
    installed,
    supports_steer: true,
    default_model: null,
    models: [],
    auth: {
      authorize_url: null,
      user_code: null,
      needs_code: false,
      account_label: null,
      message: "",
      ...auth,
    },
  };
}

function renderCodingTools(states, { onOpenSection = () => {} } = {}) {
  const jsx = (type, props) => ({ type, props });
  const setters = [];
  const savedSettings = [];
  let idx = 0;
  const CodingToolsSection = loadTs("./settings/CodingToolsSection.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useId: () => "id",
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        const calls = [];
        setters[i] = calls;
        return [val, next => calls.push(next)];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "../ConfirmDialog": { default: "ConfirmDialog" },
    "../ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "../ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "../appearance": { useAppearance: () => [{ workSteps: "shown" }, () => {}] },
    "../problem": { retryable: (cause, retry) => ({ cause, retry }), PlainError: Error },
    "../ProviderIcon": { default: "ProviderIcon" },
    "../work": {
      ...work,
      updateWorkSettings: async body => {
        savedSettings.push(body);
        return { default_permission_mode: body.default_permission_mode, updated_at: "2026-11-29T00:00:00Z" };
      },
    },
  }).default;
  const tree = CodingToolsSection({
    desktopMode: true,
    desktopHost: "http://192.168.0.19:8000",
    status: null,
    linked: false,
    onOpenSection,
    onOpenServerSettings() {},
    onChanged() {},
  });
  return { tree, setters, savedSettings };
}

function codingRow(tree, name) {
  return elements(tree).find(n => n.type === "li" && textOf(n).includes(name));
}

test("the Coding tools section shows one switch and one status and button per tool", () => {
  const harnesses = [
    codingHarness("inkling", "Inkling", {
      status: "unavailable",
      login_method: "local",
      message: "Download Chat & thinking in Kadan Server → AI models.",
    }),
    codingHarness("codex", "Codex", { status: "sign_in_required", login_method: "device_code" }),
    codingHarness("claude", "Claude Code", { status: "ready", login_method: "oauth_code" }),
    codingHarness("grok", "Grok", { status: "unavailable", login_method: "api_key" }, false),
  ];
  // State order: harnesses, loading, busy, error, expandedSignIn, signInInputs, defaultPermissionMode, confirmSignOut, copiedCode
  const opened = [];
  const { tree, setters, savedSettings } = renderCodingTools(
    [harnesses, false, false, "", null, {}, "full_auto", null, null],
    { onOpenSection: id => opened.push(id) },
  );
  const fullText = textOf(tree);
  assert.ok(fullText.includes("Ask me before making changes"));
  assert.ok(fullText.includes("Your coding tool asks before it changes files or runs commands."));
  for (const old of ["Default access", "Full access", "Supervised", "Coding assistants", "Check", "Kadan Server"]) {
    assert.ok(!fullText.includes(old), old);
  }

  for (const [name, status, button] of [
    ["Inkling", "AI model needed", "Open AI models"],
    ["Codex", "Sign in needed", "Sign in"],
    ["Claude Code", "Ready", "Sign out"],
    ["Grok", "Not installed", null],
  ]) {
    const row = codingRow(tree, name);
    const pills = elements(row).filter(n => n.type === "StatusPill");
    assert.equal(pills.length, 1, name);
    assert.equal(textOf(pills[0]), status);
    const buttons = elements(row).filter(n => n.type === "Button" || n.type === "button");
    assert.equal(buttons.length, button ? 1 : 0, name);
    if (button) assert.equal(textOf(buttons[0]), button);
  }
  assert.ok(textOf(codingRow(tree, "Grok")).includes("Install Grok on this computer, and Kadan will find it."));

  elements(codingRow(tree, "Inkling")).find(n => n.type === "Button").props.onClick();
  assert.deepEqual(opened, ["ai-models"]);

  elements(codingRow(tree, "Claude Code")).find(n => n.type === "Button").props.onClick();
  assert.equal(setters[7].length, 1);
  assert.equal(setters[7][0].id, "claude");

  const toggle = elements(tree).find(n => n.props?.role === "switch");
  assert.equal(toggle.props.checked, false);
  toggle.props.onChange({ target: { checked: true } });
  assert.equal(JSON.stringify(savedSettings), JSON.stringify([{ default_permission_mode: "ask" }]));

  const depthSelect = elements(tree).find(n => n.type === "select" && n.props?.className === "settings-depth-select");
  assert.equal(depthSelect.props.value, 2);
  depthSelect.props.onChange({ target: { value: "5" } });
  assert.equal(JSON.stringify(savedSettings.at(-1)), JSON.stringify({ max_subagent_depth: 5 }));

  const switches = elements(tree).filter(n => n.props?.role === "switch");
  const preferSwitch = switches.at(-1);
  assert.equal(preferSwitch.props.checked, false);
  preferSwitch.props.onChange({ target: { checked: true } });
  assert.equal(JSON.stringify(savedSettings.at(-1)), JSON.stringify({ prefer_kadan_subagents: true }));
});

test("the Coding tools section guides sign-in with a code to copy, a labelled field, and a confirmed sign-out", () => {
  const harnesses = [
    codingHarness("codex", "Codex", {
      status: "waiting",
      login_method: "device_code",
      authorize_url: "https://example.test/device",
      user_code: "ABCD-1234",
    }),
    codingHarness("grok", "Grok", {
      status: "sign_in_required",
      login_method: "api_key",
      authorize_url: "https://example.test/keys",
    }),
  ];
  const claude = codingHarness("claude", "Claude Code", { status: "ready", login_method: "oauth_code" });
  const { tree } = renderCodingTools([harnesses, false, false, "", "grok", {}, "ask", claude, null]);

  const codex = codingRow(tree, "Codex");
  const codexText = textOf(codex);
  assert.ok(codexText.includes("Signing in…"));
  assert.ok(codexText.includes("Start over"));
  assert.ok(codexText.includes("Open sign-in"));
  assert.ok(codexText.includes("Enter this code on the page that opens."));
  assert.ok(codexText.includes("ABCD-1234"));
  assert.ok(elements(codex).some(n => n.type === "Button" && textOf(n).includes("Copy")));

  const grok = codingRow(tree, "Grok");
  const grokText = textOf(grok);
  assert.ok(grokText.includes("Get a key"));
  const label = elements(grok).find(n => n.type === "label");
  assert.equal(textOf(label), "Grok key");
  const input = elements(grok).find(n => n.type === "input");
  assert.equal(input.props.id, label.props.htmlFor);
  assert.equal(input.props.type, "password");
  assert.ok(grokText.includes("Get a key from your xAI account, then paste it here."));

  assert.equal(elements(tree).find(n => n.props?.role === "switch").props.checked, true);

  const dialog = elements(tree).find(n => n.type === "ConfirmDialog");
  assert.equal(dialog.props.title, "Sign out of Claude Code?");
  assert.equal(dialog.props.confirm, "Sign out");
  assert.equal(dialog.props.message, "Tasks can't use Claude Code until you sign in again.");
});

test("WorkThreadView enables screenshot attachment control and queues image follow-ups for Inkling threads", async () => {
  const jsx = (type, props) => ({ type, props });
  const sentCalls = [];
  const sampleDataUrl =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII=";
  const detail = {
    thread: {
      id: "thr-ink-active",
      project_id: "proj-1",
      title: "Active Inkling run",
      harness: "inkling",
      model: "inkling-2-mini-iq4-nl",
      run_status: "running",
      bucket: "working",
      snoozed_until: null,
      pending_requests: [],
      version: 2,
    },
    project: { id: "proj-1", title: "Kadan", root_path: "/repo", version: 1 },
    runs: [],
    activity: [
      { id: "u1", kind: "user_message", text: "Check screenshot", data: { image_count: 1 } },
    ],
  };
  const harnesses = [
    {
      id: "inkling",
      display_name: "Inkling",
      installed: true,
      supports_steer: true,
      supports_images: true,
      default_model: "inkling-2-mini-iq4-nl",
      models: [{ id: "inkling-2-mini-iq4-nl", label: "Inkling 2 Mini" }],
      auth: { status: "ready", login_method: "local", message: "Ready on Kadan Server." },
    },
  ];
  const states = [
    detail,
    harnesses,
    [],
    "",
    "",
    false,
    false,
    "",
    "Look at this screenshot next",
    false,
    "",
    false,
    [{ name: "bug.png", dataUrl: sampleDataUrl }],
    false,
  ];
  let idx = 0;

  const WorkThreadView = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
    "./work": {
      ...work,
      getWorkThreadDetail: async () => detail,
      sendWorkMessage: async (id, body) => {
        sentCalls.push({ id, body });
        return { id: "run-2" };
      },
    },
  }).default;

  const tree = WorkThreadView({ threadId: "thr-ink-active", onChanged() {}, onDeleted() {} });
  const nodes = elements(tree);
  const fullText = textOf(tree);

  const menu = nodes.find(n => n.type === "ChatComposer").props.more;
  assert.equal(nodes.find(n => n.type === "ChatComposer").props.attach, undefined);
  // Pasted pictures go the same way as chosen ones.
  assert.equal(typeof nodes.find(n => n.type === "ChatComposer").props.onFiles, "function");
  assert.equal(nodes.find(n => n.type === "input" && n.props.type === "file").props["aria-label"], "Attach pictures");
  assert.equal(menu.find(item => item.label === "Attach pictures…").disabled, false);
  const steerBtn = menu.find(item => item.label === "Send now");
  assert.ok(steerBtn);
  assert.equal(steerBtn.disabled, true);
  assert.equal(steerBtn.title, "Messages with pictures are sent after this step.");

  const queueBtn = menu.find(item => item.label === "Send after this step");
  assert.ok(queueBtn);
  assert.equal(queueBtn.disabled, false);

  const composer = nodes.find(n => n.type === "ChatComposer");
  assert.equal(composer.props.canSend, true);
  composer.props.onSubmit();
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(sentCalls.length, 1);
  assert.equal(sentCalls[0].id, "thr-ink-active");
  assert.equal(sentCalls[0].body.mode, "queue");
  assert.deepEqual(sentCalls[0].body.images, [sampleDataUrl]);
});

test("sidebar helpers format snooze time, timestamps, badges and search matches", () => {
  const now = Date.parse("2026-11-27T12:00:00Z");
  assert.equal(work.snoozeRemaining(new Date(now + 45 * 60000).toISOString(), now), "45m");
  assert.equal(work.snoozeRemaining(new Date(now + 130 * 60000).toISOString(), now), "2h");
  assert.equal(work.snoozeRemaining(new Date(now + 3 * 86400000).toISOString(), now), "3d");
  assert.equal(work.snoozeRemaining(new Date(now - 1000).toISOString(), now), null);
  assert.equal(work.relativeTime(new Date(now - 20000).toISOString(), now), "now");
  assert.equal(work.relativeTime(new Date(now - 3 * 60000).toISOString(), now), "3m");
  assert.equal(work.relativeTime(new Date(now - 5 * 3600000).toISOString(), now), "5h");
  assert.equal(work.relativeTime(new Date(now - 2 * 86400000).toISOString(), now), "2d");
  assert.equal(work.projectInitials("ghalrym/Kadan"), "GK");
  assert.equal(work.projectInitials("Aidoru"), "AI");
  const thread = { title: "Fix login", harness: "codex" };
  assert.equal(work.matchesThreadQuery(thread, "LOGIN"), true);
  assert.equal(work.matchesThreadQuery(thread, "codex"), true);
  assert.equal(work.matchesThreadQuery(thread, "kadan", "ghalrym/Kadan"), true);
  assert.equal(work.matchesThreadQuery(thread, "deploy", "Aidoru"), false);
});

function loadModelPicker(states) {
  const jsx = (type, props) => ({ type, props });
  let idx = 0;
  return loadTs("./ModelPicker.tsx", {
    react: {
      useCallback: fn => fn,
      useLayoutEffect() {},
      useMemo: fn => fn(),
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ProblemMessage": { ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./ProviderIcon": { default: "ProviderIcon" },
    "./popover": { usePopover: () => "up" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./work": work,
  });
}

const pickerHarnesses = [
  {
    id: "inkling",
    display_name: "Inkling",
    installed: true,
    default_model: "inkling-2-mini-iq4-nl",
    models: [{ id: "inkling-2-mini-iq4-nl", label: "Inkling 2 Mini", options: { reasoning_effort: ["low", "medium", "high"] } }],
    auth: { status: "ready", login_method: "local", message: "" },
  },
  {
    id: "codex",
    display_name: "Codex",
    installed: true,
    default_model: "gpt-5.3-codex",
    models: [
      { id: "gpt-5.3-codex", label: "GPT-5.3 Codex", options: { effort: ["low", "medium", "high", "xhigh"] } },
      { id: "o3", label: "o3", options: {} },
    ],
    auth: { status: "ready", login_method: "device_code", message: "" },
  },
  {
    id: "grok",
    display_name: "Grok",
    installed: true,
    default_model: "grok-4",
    models: [{ id: "grok-4", label: "Grok 4", options: {} }],
    auth: { status: "sign_in_required", login_method: "api_key", message: "Paste your xAI access key." },
  },
];

test("ModelPicker shows the provider rail, models, reasoning levels and keeps effort on selection", () => {
  // State order: open, rail, query, highlight, favorites, indicatorTop
  const ModelPicker = loadModelPicker([true, "codex", "", 0, new Set(), 40, true]).default;
  const changes = [];
  const tree = ModelPicker({
    harnesses: pickerHarnesses,
    harnessId: "codex",
    modelId: "gpt-5.3-codex",
    options: { effort: "high" },
    onChange: (...args) => changes.push(args),
    onOpenSettings() {},
  });
  const nodes = elements(tree);
  const text = textOf(tree);

  const trigger = nodes.find(n => n.props?.className?.startsWith?.("model-picker-trigger"));
  assert.ok(textOf(trigger).includes("GPT-5.3 Codex"));
  assert.ok(textOf(trigger).includes("High"));

  const railLabels = nodes.filter(n => n.props?.className?.startsWith?.("model-picker-rail-btn")).map(n => n.props["aria-label"]);
  assert.deepEqual(railLabels, ["Favorites", "Inkling", "Codex", "Grok · Sign in needed"]);

  const items = nodes.filter(n => n.props?.role === "option");
  assert.deepEqual(items.map(n => textOf(n).replace(/Ctrl\+\d/, "")), ["GPT-5.3 Codex", "o3"]);
  // Shortcuts still work, but the rows stay free of keyboard hints.
  assert.equal(text.includes("Ctrl+1"), false);

  assert.ok(text.includes("Thinking level"));
  const levels = nodes.filter(n => n.props?.className === "model-picker-effort-item");
  assert.deepEqual(levels.map(n => textOf(n)), ["Low", "Medium", "High", "Extra high"]);
  assert.equal(levels[2].props["aria-pressed"], true);

  // Picking a level selects the highlighted model with that effort.
  levels[3].props.onClick();
  assert.equal(JSON.stringify(changes.at(-1)), JSON.stringify(["codex", "gpt-5.3-codex", { effort: "xhigh" }]));

  // Picking a model without reasoning options clears effort.
  items[1].props.onClick();
  assert.equal(JSON.stringify(changes.at(-1)), JSON.stringify(["codex", "o3", {}]));
});

test("ModelPicker explains unavailable assistants and blocks choosing their models", () => {
  const ModelPicker = loadModelPicker([true, "grok", "", 0, new Set(), null, true]).default;
  const changes = [];
  const tree = ModelPicker({
    harnesses: pickerHarnesses,
    harnessId: "codex",
    modelId: "gpt-5.3-codex",
    options: {},
    onChange: (...args) => changes.push(args),
    onOpenSettings() {},
  });
  const nodes = elements(tree);
  assert.ok(textOf(tree).includes("Grok: Sign in needed."));
  assert.ok(!textOf(tree).includes("Paste your xAI access key."));
  assert.equal(nodes.find(n => n.type === "ProblemDetails").props.detail, "Paste your xAI access key.");
  const item = nodes.find(n => n.props?.role === "option");
  assert.equal(item.props["aria-disabled"], true);
  item.props.onClick();
  assert.equal(changes.length, 0);
});

test("ModelPicker search spans every assistant", () => {
  const ModelPicker = loadModelPicker([true, "codex", "grok", 0, new Set(), null, true]).default;
  const tree = ModelPicker({
    harnesses: pickerHarnesses,
    harnessId: "codex",
    modelId: "gpt-5.3-codex",
    options: {},
    onChange() {},
  });
  const items = elements(tree).filter(n => n.props?.role === "option");
  assert.equal(items.length, 1);
  assert.ok(textOf(items[0]).includes("Grok 4"));
});

test("ModelPicker omits placeholder rows when an unavailable assistant has no models and labels ultra effort", () => {
  const harnesses = [
    {
      id: "codex",
      display_name: "Codex",
      installed: true,
      default_model: "gpt-6.2-sol",
      models: [{ id: "gpt-6.2-sol", label: "GPT-6.2-Sol", options: { effort: ["low", "ultra"] } }],
      auth: { status: "ready", login_method: "device_code", message: "" },
    },
    {
      id: "antigravity",
      display_name: "Antigravity",
      installed: true,
      default_model: null,
      models: [],
      auth: { status: "sign_in_required", login_method: "api_key", message: "Paste your Google AI key." },
    },
  ];
  const unreadyTree = loadModelPicker([true, "antigravity", "", 0, new Set(), null, true]).default({
    harnesses,
    harnessId: "codex",
    modelId: "gpt-6.2-sol",
    options: { effort: "ultra" },
    onChange() {},
    onOpenSettings() {},
  });
  assert.ok(textOf(unreadyTree).includes("Antigravity: Sign in needed."));
  assert.equal(elements(unreadyTree).filter(n => n.props?.role === "option").length, 0);
  assert.ok(!textOf(unreadyTree).includes("No models found"));

  const readyTree = loadModelPicker([true, "codex", "", 0, new Set(), null, true]).default({
    harnesses,
    harnessId: "codex",
    modelId: "gpt-6.2-sol",
    options: { effort: "ultra" },
    onChange() {},
  });
  const levels = elements(readyTree).filter(n => n.props?.className === "model-picker-effort-item");
  assert.deepEqual(levels.map(n => textOf(n)), ["Low", "Ultra"]);
});

test("ModelPicker honors per-model default_options such as Inkling High default", () => {
  const harnesses = [
    {
      id: "inkling",
      display_name: "Inkling",
      installed: true,
      default_model: "inkling-2-mini-iq4-nl",
      models: [
        {
          id: "inkling-2-mini-iq4-nl",
          label: "Inkling 2 Mini",
          options: { reasoning_effort: ["minimal", "low", "medium", "high", "xhigh"] },
          default_options: { reasoning_effort: "high" },
        },
      ],
      auth: { status: "ready", login_method: "local", message: "" },
    },
  ];
  const tree = loadModelPicker([true, "inkling", "", 0, new Set(), null, true]).default({
    harnesses,
    harnessId: "inkling",
    modelId: "inkling-2-mini-iq4-nl",
    options: {},
    onChange() {},
  });
  const nodes = elements(tree);
  const trigger = nodes.find(n => n.props?.className?.startsWith?.("model-picker-trigger"));
  assert.ok(textOf(trigger).includes("Inkling 2 Mini"));
  assert.ok(textOf(trigger).includes("High"));
  const levels = nodes.filter(n => n.props?.className === "model-picker-effort-item");
  assert.deepEqual(
    levels.map(n => textOf(n)),
    ["Minimal", "Low", "Medium", "High", "Extra high"],
  );
  assert.equal(levels[3].props["aria-pressed"], true);
});

test("coalesceWorkActivity merges adjacent reasoning rows and WorkThreadView keeps thinking collapsed", () => {
  const coalesced = work.coalesceWorkActivity([
    { id: "r1", run_id: "run-1", kind: "reasoning", text: "First thought. ", data: { streaming: true } },
    { id: "r2", run_id: "run-1", kind: "reasoning", text: "Second thought.", data: { streaming: true } },
    { id: "t1", run_id: "run-1", kind: "tool_call", text: "", data: { tool_name: "Read" } },
    { id: "r3", run_id: "run-1", kind: "reasoning", text: "\nNext step\nMore details", data: {} },
  ]);
  assert.equal(coalesced.length, 3);
  assert.equal(coalesced[0].text, "First thought. Second thought.");
  assert.equal(coalesced[0].data.streaming, true);
  assert.equal(work.reasoningPreview(coalesced[2].text), "Next step");

  const jsx = (type, props) => ({ type, props });
  const makeView = (runStatus, activity) => {
    const detail = {
      thread: {
        id: "thr-claude",
        project_id: "proj-1",
        title: "Debug thinking",
        harness: "claude",
        model: "claude-opus-4-6",
        run_status: runStatus,
        bucket: runStatus === "running" ? "working" : "default",
        snoozed_until: null,
        pending_requests: [],
        version: 1,
      },
      project: { id: "proj-1", title: "Kadan", root_path: "/repo", version: 1 },
      runs: [],
      activity,
    };
    const harnesses = [
      {
        id: "claude",
        display_name: "Claude Code",
        installed: true,
        supports_steer: false,
        default_model: "claude-opus-4-6",
        models: [{ id: "claude-opus-4-6", label: "Opus 4.6" }],
        auth: { status: "ready" },
      },
    ];
    const states = [detail, harnesses, [], "", "", false, false, "", "", false, "", false, [], false];
    let idx = 0;
    const WorkThreadView = loadTs("./WorkThreadView.tsx", {
      react: {
        useCallback: fn => fn,
        useEffect() {},
        useRef: current => ({ current }),
        useState: initial => {
          const i = idx++;
          const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
          return [val, () => {}];
        },
      },
      "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
      "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
      "./ConfirmDialog": { default: "ConfirmDialog" },
      "./FolderPickerDialog": { default: "FolderPickerDialog" },
      "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
      "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
      "./popover": { usePopover: () => "down" },
      "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
      "./ProjectPicker": { default: function ProjectPicker() { return null; } },
      "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
      "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
      "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
      "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
      "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
      "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
      "./work": work,
    }).default;
    return WorkThreadView({ threadId: "thr-claude", onChanged() {}, onDeleted() {} });
  };

  const stepsOf = (tree) => {
    const turn = elements(tree).find(n => typeof n.type === "function" && n.type.name === "TurnView");
    const turnNodes = elements(turn.type(turn.props));
    return { turnNodes, steps: turnNodes.filter(n => typeof n.type === "function" && n.type.name === "StepRow") };
  };

  // While running, live reasoning starts open and the composer shows "Working…".
  const runningTree = makeView("running", [
    { id: "u-live", run_id: "run-1", kind: "user_message", text: "Debug it", data: {} },
    { id: "r-live", run_id: "run-1", kind: "reasoning", text: "Checking adapter flags", data: { streaming: true } },
  ]);
  // The steps already say "Working…", so the composer adds no second status line.
  const composer = elements(runningTree).find(n => n.type === "ChatComposer");
  assert.equal(composer.props.status, null);
  const running = stepsOf(runningTree);
  assert.ok(textOf(running.turnNodes.find(n => n.type === "summary")).startsWith("Working…"));
  assert.equal(running.steps[0].props.live, true);
  const runningReasoning = running.steps[0].type(running.steps[0].props);
  const runningDetails = runningReasoning.type(runningReasoning.props);
  assert.equal(runningDetails.props.open, true);
  assert.ok(textOf(runningDetails).includes("Thinking…"));
  assert.ok(textOf(runningDetails).includes("Checking adapter flags"));

  // Once completed, the reply shows below a "Finished" line holding the thinking.
  const doneTree = makeView("completed", [
    { id: "r-done", run_id: "run-1", kind: "reasoning", text: "Checked adapter flags\nAll good", data: {} },
    { id: "a-done", run_id: "run-1", kind: "assistant_message", text: "Updated.", data: {} },
  ]);
  assert.equal(elements(doneTree).find(n => n.type === "ChatComposer").props.status, null);
  const done = stepsOf(doneTree);
  assert.ok(textOf(done.turnNodes.find(n => n.type === "summary")).startsWith("Run finished"));
  assert.ok(done.turnNodes.some(n => n.props?.children === "Updated."));
  assert.equal(done.steps[0].props.live, false);
  const doneReasoning = done.steps[0].type(done.steps[0].props);
  const doneDetails = doneReasoning.type(doneReasoning.props);
  assert.equal(doneDetails.props.open, undefined);
  assert.ok(textOf(doneDetails.props.children[0]).startsWith("Thought"));
  assert.ok(textOf(doneDetails.props.children[0]).includes("Checked adapter flags"));
});

test("telemetry status rows stay out of the feed and a long task shows a plain notice instead of a token meter", () => {
  const rawActivity = [
    { id: "u1", run_id: "r1", kind: "user_message", text: "Build game", data: {} },
    {
      id: "s1",
      run_id: "r1",
      kind: "status",
      text: "Step 1 (base weights, background) · cache miss · ctx 2348/65536",
      data: { telemetry: { prompt_tokens: 2348, stored_tokens: 2884, context_limit: 65536 } },
    },
    { id: "s2", run_id: "r1", kind: "status", text: "", data: { compaction: { tier: "prune" } } },
    {
      id: "s3",
      run_id: "r1",
      kind: "status",
      text: "Step 2 (base weights, background) · ctx 60000/65536",
      data: { telemetry: { prompt_tokens: 60000, stored_tokens: 60000, context_limit: 65536 } },
    },
    { id: "a1", run_id: "r1", kind: "assistant_message", text: "Done.", data: {} },
  ];

  assert.deepEqual({ ...work.extractContextUsage(rawActivity.slice(0, 2)) }, { used: 2884, limit: 65536, percent: 4 });
  assert.equal(work.isContextNearlyFull(work.extractContextUsage(rawActivity.slice(0, 2))), false);
  const usage = work.extractContextUsage(rawActivity);
  assert.deepEqual({ ...usage }, { used: 60000, limit: 65536, percent: 92 });
  assert.equal(work.isContextNearlyFull(usage), true);
  assert.equal(work.isContextNearlyFull(null), false);

  const visible = work.coalesceWorkActivity(rawActivity);
  assert.deepEqual(Array.from(visible, i => i.id), ["u1", "a1"]);

  const jsx = (type, props) => ({ type, props });
  const detail = {
    thread: {
      id: "thr-ctx",
      project_id: "proj-1",
      title: "Platformer",
      harness: "inkling",
      model: "inkling-2-mini-iq4-nl",
      run_status: "completed",
      bucket: "default",
      snoozed_until: null,
      pending_requests: [],
      version: 1,
    },
    project: { id: "proj-1", title: "Game", root_path: "/repo", version: 1 },
    runs: [],
    activity: rawActivity,
  };
  const harnesses = [
    {
      id: "inkling",
      display_name: "Inkling",
      installed: true,
      supports_steer: true,
      supports_images: true,
      default_model: "inkling-2-mini-iq4-nl",
      models: [{ id: "inkling-2-mini-iq4-nl", label: "Inkling 2 Mini" }],
      auth: { status: "ready", login_method: "local", message: "" },
    },
  ];
  const states = [detail, harnesses, [], "", "", false, false, "", "", false, "", false, [], false];
  let idx = 0;
  const WorkThreadView = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
    "./work": work,
  }).default;

  let startedNew = 0;
  const tree = WorkThreadView({ threadId: "thr-ctx", onStartNew() { startedNew++; }, onChanged() {}, onDeleted() {} });
  const nodes = elements(tree);
  const fullText = textOf(tree);

  // Step telemetry text never renders in the feed, and no token counts show.
  assert.ok(!fullText.includes("Step 1"));
  assert.ok(!fullText.includes("base weights"));
  assert.ok(!fullText.includes("66k"));
  const turns = nodes.filter(n => typeof n.type === "function" && n.type.name === "TurnView");
  assert.equal(turns.length, 1);
  assert.equal(turns[0].props.turn.steps.length, 0);
  assert.equal(turns[0].props.turn.replies.length, 1);

  const notice = nodes.find(n => n.type === "Notice" && textOf(n).includes("getting long"));
  assert.ok(notice);
  assert.equal(textOf(notice), "This task is getting long. A new task may work better.New task");
  notice.props.actions.props.onClick();
  assert.equal(startedNew, 1);
});

test("groupWorkTurns collapses each turn into plain steps and keeps every detail", () => {
  const items = work.coalesceWorkActivity([
    { id: "u1", run_id: "run-1", kind: "user_message", text: "Fix the build", data: { mode: "send" } },
    { id: "r1", run_id: "run-1", kind: "reasoning", text: "Look at config", data: {} },
    { id: "t1", run_id: "run-1", kind: "tool_call", text: "", data: { call_id: "c1", tool_name: "Bash", arguments: { command: "npm test" } } },
    { id: "t1r", run_id: "run-1", kind: "tool_result", text: "1 failing", data: { call_id: "c1", tool_name: "Bash", is_error: true } },
    { id: "a1", run_id: "run-1", kind: "assistant_message", text: "Fixing the config.", data: {} },
    { id: "u2", run_id: "run-2", kind: "user_message", text: "Also lint", data: { mode: "steer" } },
    { id: "t2", run_id: "run-1", kind: "tool_call", text: "", data: { call_id: "c2", tool_name: "Edit", arguments: { file_path: "/repo/src/vite.config.ts" } } },
    { id: "f2", run_id: "run-1", kind: "file_change", text: "", data: { file_path: "/repo/src/vite.config.ts", change_type: "edit" } },
    { id: "t2r", run_id: "run-1", kind: "tool_result", text: "ok", data: { call_id: "c2", tool_name: "Edit" } },
    { id: "f3", run_id: "run-1", kind: "file_change", text: "+a", data: { file_path: "C:\\repo\\a.ts", change_type: "add" } },
    { id: "f4", run_id: "run-1", kind: "file_change", text: "+b", data: { file_path: "/repo/b.ts", change_type: "added" } },
    { id: "p1", run_id: "run-1", kind: "pending_request", text: "Run tests?", data: {} },
    { id: "a2", run_id: "run-1", kind: "assistant_message", text: "Fixed.", data: {} },
    { id: "e1", run_id: "run-1", kind: "error", text: "trace", data: {} },
    { id: "u3", run_id: "run-3", kind: "user_message", text: "Thanks", data: { mode: "queue" } },
  ]);
  const turns = work.groupWorkTurns(items);
  assert.equal(turns.length, 2);
  const [first, second] = turns;
  assert.equal(first.prompt.id, "u1");
  assert.deepEqual(plain(first.updates.map(i => i.id)), ["u2"]);
  assert.deepEqual(plain(first.steps.map(s => [s.kind, s.summary])), [
    ["thinking", ""],
    ["action", "Ran a command"],
    ["message", ""],
    ["action", "Edited vite.config.ts"],
    ["files", "Created 2 files"],
    ["note", ""],
  ]);
  assert.equal(first.stepCount, 4);
  assert.equal(first.steps[1].failed, true);
  assert.deepEqual(plain(first.steps[1].items.map(i => i.id)), ["t1", "t1r"]);
  assert.deepEqual(plain(first.steps[3].items.map(i => i.id)), ["t2", "f2", "t2r"]);
  assert.deepEqual(plain(first.steps[4].items.map(i => i.id)), ["f3", "f4"]);
  assert.deepEqual(plain(first.replies.map(i => i.id)), ["a2"]);
  assert.deepEqual(plain(first.problems.map(i => i.id)), ["e1"]);
  assert.equal(second.prompt.id, "u3");
  assert.equal(second.steps.length, 0);

  // Every original row lands in exactly one place.
  const placed = turns.flatMap(t => [t.prompt, ...t.updates, ...t.steps.flatMap(s => s.items), ...t.replies, ...t.problems].filter(Boolean).map(i => i.id));
  assert.deepEqual(plain(placed.sort()), plain(items.map(i => i.id).sort()));
});

test("Work progress, step and approval wording stays plain", () => {
  assert.equal(work.progressLabel("running", 0), "Working…");
  assert.equal(work.progressLabel("running", 2), "Working… · 2 steps");
  assert.equal(work.progressLabel("waiting", 1), "Waiting for you · 1 step");
  assert.equal(work.progressLabel("completed", 1), "Run finished · 1 step");
  assert.equal(work.progressLabel("completed", 3), "Run finished · 3 steps");
  assert.equal(work.progressLabel("completed", 0), "Run finished");
  assert.equal(work.progressLabel("failed", 2), "Failed · 2 steps");
  assert.equal(work.progressLabel("cancelled", 2), "Stopped · 2 steps");
  assert.equal(work.progressLabel("interrupted", 2), "Stopped · 2 steps");
  assert.equal(work.workProgressStatus("running"), "Working…");
  assert.equal(work.workProgressStatus("queued"), "Waiting to start…");
  assert.equal(work.workProgressStatus("waiting"), null);
  assert.equal(work.workStatusLabel("queued"), "Waiting to start");
  assert.equal(work.workStatusLabel("cancelled"), "Stopped");

  assert.equal(work.describeToolStep("npm run build", { command: "npm run build" }), "Ran a command");
  assert.equal(work.describeToolStep("run_command", {}), "Ran a command");
  assert.equal(work.describeToolStep("Read", { file_path: "/a/b/app.ts" }), "Read app.ts");
  assert.equal(work.describeToolStep("read_file", {}), "Read a file");
  assert.equal(work.describeToolStep("write_file", { path: "src\\main.rs" }), "Edited main.rs");
  assert.equal(work.describeToolStep("Grep", {}), "Searched files");
  assert.equal(work.describeToolStep("WebSearch", {}), "Looked online");
  assert.equal(work.describeToolStep("TodoWrite", {}), "Updated the plan");
  assert.equal(work.describeToolStep("mcp__thing", {}), "Used a tool");
  // The command, pattern or address shows beside the summary; files are already named in it.
  assert.equal(work.toolStepDetail("shell", { command: "npm test" }), "npm test");
  assert.equal(work.toolStepDetail("exec", { command: ["git", "status"] }), "git status");
  assert.equal(work.toolStepDetail("Grep", { pattern: "TODO" }), "TODO");
  assert.equal(work.toolStepDetail("WebFetch", { url: "https://example.com" }), "https://example.com");
  assert.equal(work.toolStepDetail("Read", { file_path: "/a/b/app.ts" }), "");
  assert.equal(work.describeFileChanges([{ data: { file_path: "/x/gone.ts", change_type: "delete" } }]), "Deleted gone.ts");
  assert.equal(work.describeFileChanges([{ data: { file_path: "/x/a.ts", change_type: "add" } }, { data: { file_path: "/x/b.ts", change_type: "modified" } }]), "Changed 2 files");

  assert.equal(work.approvalQuestion({ tool_name: "bash", arguments: { command: "rm" } }, "Codex"), "Allow Codex to run a command?");
  assert.equal(work.approvalQuestion({ tool_name: "Edit", arguments: { file_path: "/r/app.ts" } }, "Claude Code"), "Allow Claude Code to edit app.ts?");
  assert.equal(work.approvalQuestion({ tool_name: null, arguments: null }, null), "Allow the coding tool to continue?");
});

test("WorkThreadView defaults to Full access, toggles Supervised mode, and preserves permission_mode across model switches", async () => {
  assert.equal(work.permissionModeOf({}), "full_auto");
  assert.equal(work.permissionModeOf({}, "ask"), "ask");
  assert.equal(work.permissionModeOf({ permission_mode: "ask" }), "ask");
  assert.equal(work.permissionModeOf({ permission_mode: "full_auto" }, "ask"), "full_auto");

  const jsx = (type, props) => ({ type, props });
  const patches = [];
  const detail = {
    thread: {
      id: "thr-perm",
      project_id: "proj-1",
      title: "Platformer",
      harness: "inkling",
      model: "inkling-2-mini-iq4-nl",
      model_options: { reasoning_effort: "high" },
      run_status: "completed",
      bucket: "default",
      snoozed_until: null,
      pending_requests: [],
      version: 3,
    },
    project: { id: "proj-1", title: "Game", root_path: "/repo", version: 1 },
    runs: [],
    activity: [],
  };
  const harnesses = [
    {
      id: "inkling",
      display_name: "Inkling",
      installed: true,
      supports_steer: true,
      supports_images: true,
      default_model: "inkling-2-mini-iq4-nl",
      models: [{ id: "inkling-2-mini-iq4-nl", label: "Inkling 2 Mini" }],
      auth: { status: "ready", login_method: "local", message: "" },
    },
  ];
  const makeView = (threadOptions, defaultPerm = "full_auto") => {
    const d = { ...detail, thread: { ...detail.thread, model_options: threadOptions } };
    const states = [d, harnesses, [], "", "", false, false, "", "", false, "", false, [], false, {}, defaultPerm];
    let idx = 0;
    const WorkThreadView = loadTs("./WorkThreadView.tsx", {
      react: {
        useCallback: fn => fn,
        useEffect() {},
        useRef: current => ({ current }),
        useState: initial => {
          const i = idx++;
          const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
          return [val, () => {}];
        },
      },
      "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
      "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
      "./ConfirmDialog": { default: "ConfirmDialog" },
      "./FolderPickerDialog": { default: "FolderPickerDialog" },
      "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
      "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
      "./popover": { usePopover: () => "down" },
      "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
      "./ProjectPicker": { default: function ProjectPicker() { return null; } },
      "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
      "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
      "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
      "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
      "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
      "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
      "./work": {
        ...work,
        getWorkThreadDetail: async () => d,
        updateWorkThread: async (id, body) => {
          patches.push({ id, body });
          return d.thread;
        },
      },
    }).default;
    return WorkThreadView({ threadId: "thr-perm", onChanged() {}, onDeleted() {} });
  };

  // Full access by default -> clicking switches to Supervised ("ask") while preserving reasoning_effort.
  const defaultFullTree = makeView({ reasoning_effort: "high" });
  const accessBtn = tree => elements(elements(tree).find(n => n.type === "ChatComposer").props.tools)
    .find(n => n.props?.className?.startsWith?.("work-access-btn"));
  const defaultFullBtn = accessBtn(defaultFullTree);
  assert.ok(defaultFullBtn);
  assert.equal(defaultFullBtn.props["aria-pressed"], false);
  assert.equal(textOf(defaultFullBtn), "Makes changes without asking");
  defaultFullBtn.props.onClick();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(patches.length, 1);
  assert.equal(
    JSON.stringify(patches[0].body.model_options),
    JSON.stringify({ reasoning_effort: "high", permission_mode: "ask" }),
  );

  // Supervised active -> clicking switches back to Full access ("full_auto") and model picker preserves "ask".
  const supervisedTree = makeView({ reasoning_effort: "high", permission_mode: "ask" });
  const supervisedBtn = accessBtn(supervisedTree);
  assert.equal(supervisedBtn.props["aria-pressed"], true);
  assert.equal(textOf(supervisedBtn), "Asks before making changes");
  supervisedBtn.props.onClick();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(patches.length, 2);
  assert.equal(
    JSON.stringify(patches[1].body.model_options),
    JSON.stringify({ reasoning_effort: "high", permission_mode: "full_auto" }),
  );

  const supervisedPicker = elements(supervisedTree).find(n => typeof n.type === "function" && n.type.name === "ModelPicker");
  supervisedPicker.props.onChange("inkling", "inkling-2-mini-iq4-nl", { reasoning_effort: "xhigh" });
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(patches.length, 3);
  assert.equal(
    JSON.stringify(patches[2].body.model_options),
    JSON.stringify({ reasoning_effort: "xhigh", permission_mode: "ask" }),
  );

  // Full access active -> model picker change preserves permission_mode="full_auto".
  const fullTree = makeView({ reasoning_effort: "high", permission_mode: "full_auto" });
  const fullPicker = elements(fullTree).find(n => typeof n.type === "function" && n.type.name === "ModelPicker");
  fullPicker.props.onChange("inkling", "inkling-2-mini-iq4-nl", { reasoning_effort: "xhigh" });
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(patches.length, 4);
  assert.equal(
    JSON.stringify(patches[3].body.model_options),
    JSON.stringify({ reasoning_effort: "xhigh", permission_mode: "full_auto" }),
  );
});

test("mergeWorkActivity orders by position and WorkThreadView offers Show earlier activity when tail-windowed", async () => {
  const merged = work.mergeWorkActivity(
    [
      { id: "a1", position: 100, kind: "user_message", text: "Earlier", data: {} },
      { id: "a2", position: 250, kind: "reasoning", text: "Old streaming", data: { streaming: true } },
    ],
    [
      { id: "a2", position: 250, kind: "reasoning", text: "Final reasoning", data: {} },
      { id: "a3", position: 350, kind: "assistant_message", text: "Latest reply", data: {} },
    ],
  );
  assert.equal(
    JSON.stringify(Array.from(merged, i => [i.id, i.position, i.text])),
    JSON.stringify([
      ["a1", 100, "Earlier"],
      ["a2", 250, "Final reasoning"],
      ["a3", 350, "Latest reply"],
    ]),
  );

  const jsx = (type, props) => ({ type, props });
  const loadedPages = [];
  const detail = {
    thread: {
      id: "thr-long",
      project_id: "proj-1",
      title: "Long Claude thread",
      harness: "claude",
      model: "claude-opus-5-5",
      run_status: "completed",
      bucket: "default",
      snoozed_until: null,
      pending_requests: [],
      version: 10,
    },
    project: { id: "proj-1", title: "Videos", root_path: "/repo", version: 1 },
    runs: [],
    activity: [
      { id: "a249", position: 249, kind: "assistant_message", text: "Middle", data: {} },
      { id: "a548", position: 548, kind: "assistant_message", text: "Newest", data: {} },
    ],
  };
  const states = [detail, [], [], "", "", false, false, "", "", false, "", false, [], false];
  let idx = 0;

  const WorkThreadView = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
    "./work": {
      ...work,
      listWorkActivity: async (id, params) => {
        loadedPages.push({ id, params });
        return [{ id: "a49", position: 49, kind: "user_message", text: "Older", data: {} }];
      },
    },
  }).default;

  const tree = WorkThreadView({ threadId: "thr-long", onChanged() {}, onDeleted() {} });
  const loadBtn = elements(tree).find(
    n => n.type === "button" && n.props?.className === "work-load-earlier",
  );
  assert.ok(loadBtn);
  assert.equal(textOf(loadBtn), "Show earlier activity");
  loadBtn.props.onClick();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(loadedPages.length, 1);
  assert.equal(loadedPages[0].id, "thr-long");
  assert.equal(loadedPages[0].params.before_position, 249);
  assert.equal(loadedPages[0].params.limit, 200);
});


test("multi-computer Work helpers format statuses, unavailable notices, and computer search", () => {
  const notInstalled = {
    id: "codex",
    display_name: "Codex",
    installed: false,
    auth: { status: "unavailable", login_method: "device_code", message: "" },
  };
  const notSignedIn = {
    id: "claude",
    display_name: "Claude Code",
    installed: true,
    auth: { status: "sign_in_required", login_method: "oauth_code", message: "" },
  };
  const ready = {
    id: "inkling",
    display_name: "Inkling",
    installed: true,
    auth: { status: "ready", login_method: "local", message: "" },
  };
  assert.equal(work.harnessMachineStatus(notInstalled).label, "Not installed");
  assert.equal(work.harnessMachineStatus(notSignedIn).label, "Sign in needed");
  assert.equal(work.harnessMachineStatus(ready).label, "Ready");
  assert.equal(
    work.describeHarnessUnavailableOnMachine(notInstalled, "Work Laptop"),
    "Codex on Work Laptop: Not installed.",
  );
  assert.equal(
    work.describeHarnessUnavailableOnMachine(notSignedIn, "Work Laptop"),
    "Claude Code on Work Laptop: Sign in needed.",
  );
  assert.equal(work.describeHarnessUnavailableOnMachine(ready, "Work Laptop"), null);
  assert.equal(work.describeHarnessUnavailableOnMachine(notSignedIn), "Claude Code: Sign in needed.");
  assert.equal(
    work.matchesThreadQuery(
      { id: "t1", title: "Refactor router", harness: "codex", machine_name: "Omarchy Desktop" },
      "omarchy",
      "Kadan",
    ),
    true,
  );
});

test("ProjectPicker groups projects under computers with online/offline indicators and per-computer Add folder", () => {
  const jsx = (type, props) => ({ type, props });
  const added = [];
  const ProjectPicker = loadTs("./ProjectPicker.tsx", {
    react: {
      useCallback: fn => fn,
      useMemo: fn => fn(),
      useRef: current => ({ current }),
      useState: () => [true, () => {}],
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
  }).default;

  const machines = [
    { id: "m-host", display_name: "Omarchy Desktop", role: "host", os: "linux", online: true },
    { id: "m-laptop", display_name: "Work Laptop", role: "remote", os: "windows", online: false },
  ];
  const projects = [
    { id: "p-1", title: "Kadan", root_path: "/home/ai/Kadan", machine_id: "m-host", machine_name: "Omarchy Desktop", machine_online: true },
    { id: "p-2", title: "Kadan", root_path: "C:\\Code\\Kadan", machine_id: "m-laptop", machine_name: "Work Laptop", machine_online: false },
  ];

  const tree = ProjectPicker({
    projects,
    machines,
    value: "p-1",
    onChange() {},
    onAddFolder: id => added.push(id),
    onManage() {},
  });
  const fullText = textOf(tree);
  assert.ok(fullText.includes("Kadan · Omarchy Desktop"));
  assert.ok(fullText.includes("Work Laptop"));
  assert.ok(fullText.includes("Offline"));
  assert.ok(fullText.includes("Add folder on Omarchy Desktop"));
  assert.ok(!fullText.includes("Add folder on Work Laptop"));

  const addBtn = elements(tree).find(
    n => n.type === "button" && textOf(n).includes("Add folder on Omarchy Desktop"),
  );
  assert.ok(addBtn);
  addBtn.props.onClick();
  assert.deepEqual(added, ["m-host"]);
});

test("WorkThreadView shows unavailable harness notice, offline notice, and clean computer header without Finished or Started by clutter", () => {
  const jsx = (type, props) => ({ type, props });
  const detail = {
    thread: {
      id: "thr-off",
      project_id: "proj-2",
      machine_id: "m-laptop",
      machine_name: "Work Laptop",
      machine_online: false,
      origin_participant_id: "part-dot",
      title: "Fix Windows path handling",
      harness: "codex",
      model: "gpt-6.2",
      run_status: "completed",
      bucket: "default",
      snoozed_until: null,
      pending_requests: [],
      version: 2,
    },
    project: {
      id: "proj-2",
      title: "Kadan",
      root_path: "C:\\Code\\Kadan",
      machine_id: "m-laptop",
      machine_name: "Work Laptop",
      machine_online: false,
      version: 1,
    },
    runs: [],
    activity: [],
  };
  const states = [detail, [], [], "", "", false, false, "", "Follow up", false, "", false, [], false];
  let idx = 0;

  const WorkThreadView = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": {
      isDesktopApp: () => false,
      pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }),
      getDesktopWorkComputer: async () => null,
    },
    "./work": work,
  }).default;

  const tree = WorkThreadView({
    threadId: "thr-off",
    participantNames: { "part-dot": "Dot" },
    onChanged() {},
    onDeleted() {},
  });
  const fullText = textOf(tree);
  assert.ok(fullText.includes("Work Laptop"));
  assert.equal(fullText.includes("Started by"), false);
  assert.equal(fullText.includes("Finished"), false);
  assert.ok(fullText.includes("Work Laptop is offline."));
  assert.equal(elements(tree).find(n => n.type === "ChatComposer").props.canSend, false);

  // Now check new thread on online computer with unavailable harness selected: Send disabled & notice shown
  const onlineProjects = [
    { id: "proj-3", title: "Kadan", root_path: "/repo", machine_id: "m-laptop", machine_name: "Work Laptop", machine_online: true, version: 1 },
  ];
  const unavailableHarnesses = [
    {
      id: "codex",
      display_name: "Codex",
      installed: false,
      auth: { status: "unavailable", login_method: "device_code", message: "" },
      models: [],
    },
  ];
  const newStates = [null, unavailableHarnesses, onlineProjects, "proj-3", "codex::", false, false, "", "Build it", false, "", false, [], false];
  idx = 0;
  const WorkThreadViewNew = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < newStates.length ? newStates[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": {
      isDesktopApp: () => false,
      pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }),
      getDesktopWorkComputer: async () => null,
    },
    "./work": work,
  }).default;

  const opened = [];
  const newTree = WorkThreadViewNew({ threadId: null, onOpenSettings(section) { opened.push(section); }, onChanged() {}, onDeleted() {} });
  const newText = textOf(newTree);
  assert.ok(newText.includes("Codex on Work Laptop: Not installed."));
  elements(newTree).find(n => n.type === "button" && n.props.children === "Open Coding tools").props.onClick();
  assert.deepEqual(opened, ["coding-tools"]);
  assert.equal(elements(newTree).find(n => n.type === "ChatComposer").props.canSend, false);
});

function loadComputersSettings(useState) {
  const jsx = (type, props) => ({ type, props });
  const computers = loadTs("./computers.ts", { "./work": work });
  return loadTs("./ComputersSettings.tsx", {
    react: {
      useCallback: fn => fn,
      useMemo: fn => fn(),
      useRef: current => ({ current }),
      useState: useState ?? (initial => [typeof initial === "function" ? initial() : initial, () => {}]),
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./ProviderIcon": { default: "ProviderIcon" },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./computers": computers,
    "./ui": { StatusPill: "StatusPill", EmptyState: "EmptyState", Button: "Button" },
    "./work": work,
  });
}

const computerMachines = [
  {
    id: "m-host",
    display_name: "Omarchy Desktop",
    role: "host",
    os: "linux",
    online: true,
    version: 1,
    harnesses: [
      { id: "inkling", display_name: "Inkling", installed: true, auth: { status: "ready", login_method: "local", message: "" } },
    ],
  },
  {
    id: "m-laptop",
    display_name: "Work Laptop",
    role: "remote",
    os: "windows",
    online: false,
    version: 2,
    harnesses: [
      { id: "codex", display_name: "Codex", installed: false, auth: { status: "unavailable", login_method: "device_code", message: "" } },
      { id: "claude", display_name: "Claude Code", installed: true, auth: { status: "sign_in_required", login_method: "oauth_code", message: "" } },
    ],
  },
];

const computerHandlers = {
  onRenameMachine: async () => {},
  onRevokeMachine: async () => {},
  onDeleteMachine: async () => {},
  onAddFolderForMachine: async () => {},
  onAddFolder: async () => {},
  onDeleteProject: async () => {},
  onToggleBackground: async () => {},
};

test("ComputersSettings lists one card per computer with its own folders, and other folders separately", () => {
  const { default: ComputersSettings } = loadComputersSettings();
  const tree = ComputersSettings({
    machines: computerMachines,
    projects: [
      { id: "p-1", title: "Kadan", root_path: "C:\\Kadan", machine_id: "m-laptop" },
      { id: "p-2", title: "Old", root_path: "/srv/old", machine_id: null },
    ],
    desktopComputer: null,
    busy: false,
    ...computerHandlers,
  });
  const cards = elements(tree).filter(n => typeof n.type === "function" && n.type.name === "ComputerCard");
  assert.deepEqual(cards.map(c => c.props.machine.id), ["m-host", "m-laptop"]);
  assert.deepEqual([...cards[1].props.projects.map(p => p.id)], ["p-1"]);
  const text = textOf(tree);
  assert.ok(text.includes("Other folders"));
  assert.ok(!text.includes("/srv/old"), "folder locations stay hidden by default");
  assert.ok(!text.includes("No computers yet"));
});

test("ComputersSettings shows the empty state with Add folder when there are no computers or folders", () => {
  const { default: ComputersSettings } = loadComputersSettings();
  const added = [];
  const tree = ComputersSettings({
    machines: [],
    projects: [],
    desktopComputer: null,
    busy: false,
    ...computerHandlers,
    onAddFolder: async () => { added.push(true); },
  });
  const empty = elements(tree).find(n => n.type === "EmptyState");
  assert.equal(textOf(empty), "No computers yet. Open Kadan on a computer to add it.Add folder");
  empty.props.action.props.onClick();
  assert.deepEqual(added, [true]);
});

function renderComputersSection(slots, props = {}) {
  const jsx = (type, props) => ({ type, props });
  let cursor = 0;
  const { default: ComputersSection } = loadTs("./settings/ComputersSection.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect: () => {},
      useState: initial => {
        const index = cursor++;
        return [index in slots ? slots[index] : initial, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "../ComputersSettings": { default: "ComputersSettings" },
    "../FolderPickerDialog": { default: "FolderPickerDialog" },
    "../ProblemMessage": { default: "ProblemMessage" },
    "../ServerSettings": { default: "ServerSettings" },
    "../problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "../desktop": {},
    "../networkAgents": { listNetworkAgents: async () => [] },
    "../work": {},
  });
  return ComputersSection({ desktopMode: false, desktopHost: "", status: null, onChanged() {}, ...props });
}
// ComputersSection state slots: 2 error, 7 loaded.
const COMPUTERS_ERROR = 2, COMPUTERS_LOADED = 7;

test("Computers & folders shows only the problem when its first load fails, never No computers yet", () => {
  const problem = { cause: Object.assign(new Error("offline"), { status: 0 }), retry() {} };
  const tree = renderComputersSection({ [COMPUTERS_ERROR]: problem });
  const shown = elements(tree);
  const message = shown.find(n => n.type === "ProblemMessage");
  assert.equal(message.props.error, problem);
  assert.equal(message.props.onDismiss, undefined);
  assert.equal(shown.some(n => n.type === "ComputersSettings"), false);
});

test("Computers & folders keeps the list on screen when a later load fails", () => {
  const problem = { cause: new Error("offline"), retry() {} };
  const tree = renderComputersSection({ [COMPUTERS_ERROR]: problem, [COMPUTERS_LOADED]: true });
  const shown = elements(tree);
  assert.equal(typeof shown.find(n => n.type === "ProblemMessage").props.onDismiss, "function");
  assert.ok(shown.some(n => n.type === "ComputersSettings"));
});

test("Computers & folders embeds ServerSettings inline under Where Kadan runs on desktop", () => {
  const connected = [];
  let changed = 0;
  const tree = renderComputersSection(
    { [COMPUTERS_LOADED]: true },
    {
      desktopMode: true,
      desktopHost: "Home desktop",
      onServerConnected: (nextHost) => connected.push(nextHost),
      onChanged: () => { changed += 1; },
    },
  );
  const shown = elements(tree);
  const inlineServer = shown.find(n => n.type === "ServerSettings");
  assert.ok(inlineServer, "expected inline ServerSettings inside ComputersSection");
  assert.equal(inlineServer.props.inline, true);
  inlineServer.props.onConnected("This computer");
  assert.deepEqual(connected, ["This computer"]);
  assert.equal(changed, 1);
});

test("ServerSettings renders inline without Dialog/Cancel and renders inside Dialog in modal mode", () => {
  const jsx = (type, props) => ({ type, props });
  function renderServerSettings(props, slots = {}) {
    let cursor = 0;
    const { default: ServerSettings } = loadTs("./ServerSettings.tsx", {
      react: {
        useEffect: () => {},
        useState: initial => {
          const index = cursor++;
          return [index in slots ? slots[index] : initial, () => {}];
        },
      },
      "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
      "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
      "./desktop": {
        getDesktopServerConfig: async () => ({ mode: "host", active_host: "http://127.0.0.1:8000", saved_servers: [] }),
        saveDesktopServerConfig: async (cfg) => cfg,
        testDesktopServerConnection: async () => ({ ok: true }),
      },
      "./ConfirmDialog": { default: "ConfirmDialog" },
      "./Dialog": { default: "Dialog" },
      "./ProblemMessage": { default: "ProblemMessage" },
      "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
      "./runLocation": {
        CANT_REACH: "Can't reach",
        checkSummary: () => "Connected",
        connectToComputer: async () => ({ ok: true, config: { mode: "connect", active_host: "http://192.168.0.19:8000", saved_servers: [] } }),
        findSaved: () => undefined,
        normalizeAddress: (v) => v,
        runLocationLabel: (cfg) => cfg.mode === "connect" ? cfg.active_host : "This computer",
      },
      "./ui": { Button: "Button", Notice: "Notice" },
    });
    return ServerSettings(props);
  }

  // Slot 1 is mode ("host" | "connect"), slot 2 is host.
  const inlineTree = renderServerSettings({ inline: true, onConnected() {} }, { 1: "connect", 2: "192.168.0.19:8000" });
  const inlineNodes = elements(inlineTree);
  assert.equal(inlineTree.type, "div");
  assert.equal(inlineTree.props.className, "server-settings-inline");
  assert.equal(inlineNodes.some(n => n.type === "Dialog"), false);
  const inlineButtons = inlineNodes.filter(n => n.type === "Button").map(textOf);
  assert.equal(inlineButtons.includes("Cancel"), false);
  assert.ok(inlineButtons.includes("Connect"));
  const inlineHostInput = inlineNodes.find(n => n.type === "input" && n.props.value === "192.168.0.19:8000");
  assert.equal(inlineHostInput.props.autoFocus, false);

  const modalTree = renderServerSettings({ onConnected() {}, onClose() {} }, { 1: "connect", 2: "192.168.0.19:8000" });
  const modalNodes = elements(modalTree);
  assert.equal(modalTree.type, "Dialog");
  const modalButtons = modalNodes.filter(n => n.type === "Button").map(textOf);
  assert.ok(modalButtons.includes("Cancel"));
  assert.ok(modalButtons.includes("Connect"));
});

test("ComputerCard shows name and one status, coding tools summary, folder names, and the background choice", () => {
  const { ComputerCard } = loadComputersSettings();
  const toggled = [];
  const tree = ComputerCard({
    machine: { ...computerMachines[1], online: true },
    projects: [{ id: "p-1", title: "Kadan", root_path: "C:\\Kadan", machine_id: "m-laptop" }],
    isThisComputer: true,
    desktopComputer: { machine_id: "m-laptop", role: "remote", keep_available_in_background: true, auth_revoked: false },
    busy: false,
    onRename: async () => {},
    onDisconnect() {},
    onRemove() {},
    onAddFolder() {},
    onRemoveFolder() {},
    onToggleBackground: async val => { toggled.push(val); },
  });
  const pills = elements(tree).filter(n => n.type === "StatusPill").map(textOf);
  assert.deepEqual(pills, ["Online", "This computer"]);
  const text = textOf(tree);
  assert.ok(text.includes("Work Laptop"));
  assert.ok(text.includes("No coding tools ready"));
  assert.ok(!text.includes("Not installed"), "coding tool details stay collapsed");
  assert.ok(!text.includes("Windows"), "the system stays collapsed");
  assert.ok(text.includes("Keep this computer available when the window is closed"));
  assert.ok(text.includes("Add folder"));

  const list = elements(tree).find(n => typeof n.type === "function" && n.type.name === "FolderList");
  assert.ok(list, "folders are listed");

  const checkbox = elements(tree).find(n => n.type === "input" && n.props?.type === "checkbox");
  assert.equal(checkbox.props.checked, true);
  checkbox.props.onChange({ target: { checked: false } });
  assert.deepEqual(toggled, [false]);
});

test("ComputerCard details list each coding tool, the system, and folder locations", () => {
  const { ComputerCard, FolderList } = loadComputersSettings(initial => [initial === false ? true : initial, () => {}]);
  const tree = ComputerCard({
    machine: computerMachines[1],
    projects: [{ id: "p-1", title: "Kadan", root_path: "C:\\Kadan", machine_id: "m-laptop" }],
    isThisComputer: false,
    desktopComputer: null,
    busy: false,
    onRename: async () => {},
    onDisconnect() {},
    onRemove() {},
    onAddFolder() {},
    onRemoveFolder() {},
    onToggleBackground: async () => {},
  });
  const text = textOf(tree);
  assert.ok(text.includes("Connected · Windows"));
  assert.ok(text.includes("Not installed"));
  assert.ok(text.includes("Sign in needed"));
  assert.ok(!text.includes("Add folder"), "offline computers cannot add folders");
  const list = elements(tree).find(n => typeof n.type === "function" && n.type.name === "FolderList");
  // Each folder shows where it lives, without opening anything.
  assert.ok(textOf(FolderList(list.props)).includes("C:\\Kadan"));
});

test("ComputerMenu puts Rename, Disconnect, and Remove in one menu", () => {
  const { ComputerMenu } = loadComputersSettings(initial => [initial === false ? true : initial, () => {}]);
  const calls = [];
  const menuFor = machine => ComputerMenu({
    machine,
    busy: false,
    onRename: () => calls.push("rename"),
    onDisconnect: () => calls.push("disconnect"),
    onRemove: () => calls.push("remove"),
  });
  const items = tree => elements(tree).filter(n => n.props?.role === "menuitem");

  const offlineRemote = items(menuFor(computerMachines[1]));
  assert.deepEqual(offlineRemote.map(textOf), ["Rename", "Disconnect", "Remove"]);
  offlineRemote.forEach(item => item.props.onClick());
  assert.deepEqual(calls, ["rename", "disconnect", "remove"]);

  const onlineHost = items(menuFor(computerMachines[0]));
  assert.deepEqual(onlineHost.map(textOf), ["Rename"]);
});

test("FolderPickerDialog shows a breadcrumb, no git badge, selects on click, and uses the chosen folder", () => {
  const jsx = (type, props) => ({ type, props });
  const selected = [];
  const browser = {
    current_path: "C:\\Users\\Andrew",
    parent_path: "C:\\Users",
    roots: [
      { name: "Home", path: "C:\\Users\\Andrew" },
      { name: "C:\\", path: "C:\\" },
      { name: "D:\\", path: "D:\\" },
    ],
    entries: [
      { name: "Kadan", path: "C:\\Users\\Andrew\\Kadan", is_git_repo: true },
      { name: "Notes", path: "C:\\Users\\Andrew\\Notes", is_git_repo: false },
    ],
  };
  const render = selectedPath => {
    const states = ["m-laptop", browser, false, "", selectedPath];
    let idx = 0;
    const setters = [];
    const FolderPickerDialog = loadTs("./FolderPickerDialog.tsx", {
      react: {
        useCallback: fn => fn,
        useEffect() {},
        useMemo: fn => fn(),
        useRef: current => ({ current }),
        useState: () => {
          const i = idx++;
          return [states[i], value => setters.push([i, value])];
        },
      },
      "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
      "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
      "./ProblemMessage": { default: "ProblemMessage" },
      "./Dialog": { default: "Dialog" },
      "./computers": loadTs("./computers.ts", { "./work": work }),
      "./work": work,
    }).default;
    const tree = FolderPickerDialog({
      machineId: "m-laptop",
      machineName: "Work Laptop",
      onSelect: (path, machineId) => selected.push({ path, machineId }),
      onClose() {},
    });
    return { tree, setters };
  };

  const { tree, setters } = render("");
  const text = textOf(tree);
  assert.equal(tree.type, "Dialog");
  assert.equal(tree.props.title, "Choose folder on Work Laptop");
  assert.ok(text.includes("D:\\"));
  assert.ok(!text.includes("git"));
  assert.ok(!text.includes("C:\\Users\\Andrew"), "no full location is shown");
  const crumbs = elements(tree).find(n => n.type === "nav");
  assert.equal(textOf(crumbs), "C:UsersAndrew");
  assert.ok(!elements(tree).some(n => n.props?.title?.includes?.("\\")), "no location in tooltips");

  const entry = elements(tree).find(n => n.type === "button" && n.props?.className === "work-folder-entry" && textOf(n) === "Kadan");
  entry.props.onClick();
  assert.deepEqual(setters.at(-1), [4, "C:\\Users\\Andrew\\Kadan"]);

  const useButton = tree => elements(tree).find(n => n.type === "button" && n.props?.className === "primary");
  assert.equal(textOf(useButton(tree)), "Use this folder");
  useButton(tree).props.onClick();
  useButton(render("C:\\Users\\Andrew\\Kadan").tree).props.onClick();
  assert.deepEqual(selected, [
    { path: "C:\\Users\\Andrew", machineId: "m-laptop" },
    { path: "C:\\Users\\Andrew\\Kadan", machineId: "m-laptop" },
  ]);
});

test("a Work message that fails to send moves to the didn't-send banner and frees the box", async () => {
  const jsx = (type, props) => ({ type, props });
  const projects = [{ id: "proj-1", title: "Aidoru", root_path: "/repo", version: 1 }];
  const harnesses = [{
    id: "inkling", display_name: "Inkling", installed: true, supports_steer: true, supports_images: true,
    default_model: "inkling-2-mini-abliterated-iq4-nl",
    models: [{ id: "inkling-2-mini-abliterated-iq4-nl", label: "Inkling 2 Mini" }],
    auth: { status: "ready", login_method: "local", message: "" },
  }];
  const states = [null, harnesses, projects, "proj-1", "inkling::inkling-2-mini-abliterated-iq4-nl", false, false, "", "Fix the login redirect", false, "", false, [], false];
  const updates = [];
  let idx = 0;
  const WorkThreadView = loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i < states.length ? states[i] : (typeof initial === "function" ? initial() : initial);
        return [val, value => updates.push([i, value])];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
    "./work": { ...work, createWorkThread: async () => { throw new Error("offline"); } },
  }).default;

  const tree = WorkThreadView({ threadId: null, onChanged() {}, onDeleted() {} });
  elements(tree).find(n => n.type === "ChatComposer").props.onSubmit();
  await new Promise(resolve => setTimeout(resolve, 0));
  const values = updates.map(([, value]) => value);
  assert.ok(values.some(value => value?.text === "Fix the login redirect" && value.mode === "send" && Array.isArray(value.images)));
  assert.ok(values.some(value => value instanceof Error && value.message === "offline"));
  assert.ok(updates.some(([i, value]) => i === 8 && value === ""), "the draft is cleared for the banner");
});

function loadWorkView(stateByIndex, organizeCalls = []) {
  const jsx = (type, props) => ({ type, props });
  let idx = 0;
  return loadTs("./WorkThreadView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const i = idx++;
        const val = i in stateByIndex ? stateByIndex[i] : (typeof initial === "function" ? initial() : initial);
        return [val, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./FolderPickerDialog": { default: "FolderPickerDialog" },
    "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
    "./ModelPicker": { default: function ModelPicker() { return null; } },
    "./ProviderIcon": { default: function ProviderIcon() { return null; } },
    "./popover": { usePopover: () => "down" },
    "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
    "./ProjectPicker": { default: function ProjectPicker() { return null; } },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
    "./work": {
      ...work,
      organizeWorkThread: async (id, body) => { organizeCalls.push(body); return {}; },
      getWorkThreadDetail: async () => stateByIndex[0],
    },
  }).default;
}

const slimDetail = (bucket = "default", snoozedUntil = null) => ({
  thread: {
    id: "thr-slim",
    project_id: "proj-1",
    machine_id: "m-laptop",
    machine_name: "Work Laptop",
    title: "Tidy the docs",
    harness: "codex",
    model: "gpt-5.3-codex",
    run_status: "completed",
    bucket,
    snoozed_until: snoozedUntil,
    pending_requests: [],
    version: 1,
  },
  project: { id: "proj-1", title: "Kadan", root_path: "/home/someone/Kadan", machine_id: "m-laptop", version: 1 },
  runs: [],
  activity: [],
});
const slimHarnesses = [
  { id: "codex", display_name: "Codex", installed: true, supports_steer: true, supports_images: false, default_model: "gpt-5.3-codex", models: [{ id: "gpt-5.3-codex", label: "GPT-5.3 Codex" }], auth: { status: "ready", login_method: "device_code" } },
];
const twoMachines = [
  { id: "m-host", display_name: "Desk PC", role: "host", online: true, harnesses: [] },
  { id: "m-laptop", display_name: "Work Laptop", role: "remote", online: true, harnesses: [] },
];

test("Work composer shows only the text box, Send and the folder pill until there is a second computer", () => {
  const oneComputer = loadWorkView({ 0: slimDetail(), 1: slimHarnesses, 5: false, 18: [twoMachines[1]] })({ threadId: "thr-slim", onChanged() {}, onDeleted() {} });
  const composer = elements(oneComputer).find(n => n.type === "ChatComposer");
  assert.equal(composer.props.attach, undefined);
  assert.equal(composer.props.placeholder, "Ask a question or request a change…");
  assert.deepEqual(plain(composer.props.more), []);
  const toolNodes = elements(composer.props.tools);
  const folderIdx = toolNodes.findIndex(n => n.props?.className === "work-folder-pill");
  const accessIdx = toolNodes.findIndex(n => n.props?.className?.includes?.("work-access-btn"));
  assert.ok(folderIdx >= 0 && accessIdx > folderIdx, "folder pill sits inside the composer to the left of the access button");
  assert.equal(textOf(toolNodes[folderIdx]), "Kadan");
  assert.equal(composer.props.footer, undefined);
  assert.ok(!textOf(oneComputer).includes("Work Laptop"));

  const twoComputers = loadWorkView({ 0: slimDetail(), 1: slimHarnesses, 5: false, 18: twoMachines })({ threadId: "thr-slim", onChanged() {}, onDeleted() {} });
  const footer = elements(twoComputers).find(n => n.type === "ChatComposer").props.footer;
  assert.ok(textOf(footer).includes("On Work Laptop"));
  assert.ok(!JSON.stringify(plain(twoComputers)).includes("/home/someone"));

  // New task docks the composer at the bottom outside .work-new-stage with ProjectPicker to the left of the access button.
  const newTask = loadWorkView({ 0: null, 1: slimHarnesses, 2: [{ id: "p1", title: "Kadan", root_path: "/home/someone/Kadan", version: 1 }], 3: "p1", 5: false, 18: [twoMachines[1]] })({ threadId: null, onChanged() {}, onDeleted() {} });
  const stage = elements(newTask).find(n => n.props?.className === "work-new-stage");
  assert.equal(elements(stage).find(n => n.type === "ChatComposer"), undefined, "new-task composer sits at the bottom outside the centered greeting stage");
  const newComposer = elements(newTask).find(n => n.type === "ChatComposer");
  const newTools = elements(newComposer.props.tools);
  const pickerIdx = newTools.findIndex(n => typeof n.type === "function" && n.type.name === "ProjectPicker");
  const newAccessIdx = newTools.findIndex(n => n.props?.className?.includes?.("work-access-btn"));
  assert.ok(pickerIdx >= 0 && newAccessIdx > pickerIdx, "ProjectPicker sits inside the composer to the left of the access button");
});

test("Work task menu offers Move to Later, Mark done and Delete, with presets and Pick a time", async () => {
  const organizeCalls = [];
  const main = loadWorkView({ 0: slimDetail(), 1: slimHarnesses, 5: false, 9: true }, organizeCalls)({ threadId: "thr-slim", onChanged() {}, onDeleted() {} });
  const menu = elements(main).find(n => n.props?.role === "menu");
  assert.deepEqual(elements(menu).filter(n => n.type === "button").map(textOf), ["Move to Later…", "Mark done", "Delete…"]);

  const later = loadWorkView({ 0: slimDetail("snoozed", new Date(Date.now() + 3600000).toISOString()), 1: slimHarnesses, 5: false, 9: true }, organizeCalls)({ threadId: "thr-slim", onChanged() {}, onDeleted() {} });
  const laterMenu = elements(later).find(n => n.props?.role === "menu");
  assert.deepEqual(elements(laterMenu).filter(n => n.type === "button").map(textOf), ["Move to Later…", "Bring back now", "Mark done", "Delete…"]);
  assert.ok(textOf(elements(later).find(n => n.type === "header")).includes("Later until"));

  const done = loadWorkView({ 0: slimDetail("settled"), 1: slimHarnesses, 5: false, 9: true }, organizeCalls)({ threadId: "thr-slim", onChanged() {}, onDeleted() {} });
  assert.ok(elements(elements(done).find(n => n.props?.role === "menu")).some(n => n.type === "button" && textOf(n) === "Reopen"));

  const presets = loadWorkView({ 0: slimDetail(), 1: slimHarnesses, 5: false, 9: true, 23: "later" }, organizeCalls)({ threadId: "thr-slim", onChanged() {}, onDeleted() {} });
  const presetButtons = elements(elements(presets).find(n => n.props?.role === "menu")).filter(n => n.props?.role === "menuitem");
  assert.deepEqual(presetButtons.map(textOf), ["In 30 minutes", "In 2 hours", "Tomorrow morning", "Pick a time…"]);
  presetButtons[1].props.onClick();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.deepEqual(plain(organizeCalls.at(-1)), { action: "snooze", snooze_minutes: 120 });

  const pick = loadWorkView({ 0: slimDetail(), 1: slimHarnesses, 5: false, 9: true, 10: "2000-01-01T09:00", 23: "pick" }, organizeCalls)({ threadId: "thr-slim", onChanged() {}, onDeleted() {} });
  const pickNodes = elements(elements(pick).find(n => n.props?.role === "menu"));
  assert.ok(pickNodes.some(n => n.type === "input" && n.props.type === "date"));
  assert.ok(pickNodes.some(n => n.type === "input" && n.props.type === "time"));
  assert.ok(textOf(elements(pick).find(n => n.props?.role === "menu")).includes("Pick a later time."));
  assert.equal(pickNodes.find(n => n.type === "Button").props.disabled, true);
});

test("Move to Later helpers pick tomorrow morning and reject past times", () => {
  const now = new Date(2026, 10, 30, 15, 0);
  assert.deepEqual(plain(work.defaultPickedTime(now)), { date: "2026-12-01", time: "09:00" });
  assert.equal(work.pickedTimeIso("2026-11-30", "14:00", now), null);
  assert.equal(work.pickedTimeIso("", "14:00", now), null);
  assert.equal(work.pickedTimeIso("2026-12-01", "09:00", now), new Date(2026, 11, 1, 9, 0).toISOString());
  const presets = work.laterPresets(now);
  assert.deepEqual(plain(presets.map(p => p.label)), ["In 30 minutes", "In 2 hours", "Tomorrow morning"]);
  assert.equal(presets[2].snoozed_until, new Date(2026, 11, 1, 9, 0).toISOString());
  assert.equal(work.laterUntilLabel(null, now), "Later");
  assert.equal(work.laterUntilLabel(new Date(2026, 10, 30, 14, 0).toISOString(), now), "Later");
  assert.match(work.laterUntilLabel(new Date(2026, 10, 30, 17, 30).toISOString(), now), /^Later until 5:30/);
  assert.match(work.laterUntilLabel(new Date(2026, 11, 1, 9, 0).toISOString(), now), /^Later until 9:00 AM tomorrow$/);
  assert.match(work.laterUntilLabel(new Date(2026, 11, 5, 9, 0).toISOString(), now), /^Later until Dec 5/);
});

test("runsOnLabel names the computer only when there is more than one", () => {
  const cloud = { auth: { login_method: "device_code" } };
  const local = { auth: { login_method: "local" } };
  assert.equal(work.runsOnLabel([twoMachines[0]], cloud, "Desk PC"), null);
  assert.equal(work.runsOnLabel(twoMachines, null, "Work Laptop"), null);
  assert.equal(work.runsOnLabel(twoMachines, cloud, "Work Laptop"), "On Work Laptop");
  assert.equal(work.runsOnLabel(twoMachines, cloud, null), "On this computer");
  assert.equal(work.runsOnLabel(twoMachines, local, "Work Laptop"), "On Desk PC");
});

test("ModelPicker opens straight to every choice, with no shorter list in between", () => {
  // State order: open, rail, query, highlight, favorites, indicatorTop
  const states = [false, "codex", "", 0, new Set(["inkling::inkling-2-mini-iq4-nl"]), null];
  const props = {
    harnesses: pickerHarnesses,
    harnessId: "codex",
    modelId: "gpt-5.3-codex",
    options: { effort: "high" },
    onChange() {},
    onOpenSettings() {},
  };
  const tree = loadModelPicker(states).default({ ...props, open: true, onOpenChange() {} });
  const nodes = elements(tree);
  const trigger = nodes.find(n => n.props?.className?.startsWith?.("model-picker-trigger"));
  assert.equal(trigger.props["aria-label"], "AI model: GPT-5.3 Codex High");
  assert.equal(textOf(trigger), "GPT-5.3 CodexHigh");
  assert.equal(nodes.filter(n => n.props?.className?.startsWith?.("model-picker-rail-btn")).length, 4);
  const options = nodes.filter(n => n.props?.role === "option");
  assert.deepEqual(options.map(n => textOf(n).replace(/Ctrl\+\d/, "")), ["GPT-5.3 Codex", "o3"]);
  assert.ok(textOf(tree).includes("Thinking level"));
  for (const gone of ["Show all choices", "Show fewer choices", "Using Codex"]) {
    assert.ok(!textOf(tree).includes(gone), gone);
  }

  // One click on the button opens it.
  const opened = [];
  const closed = loadModelPicker(states).default({ ...props, open: false, onOpenChange: next => opened.push(next) });
  elements(closed).find(n => n.props?.className?.startsWith?.("model-picker-trigger")).props.onClick();
  assert.deepEqual(opened, [true]);
});

test("Kadan harness local status, subagent summaries, and nested helper extraction", () => {
  const kadanUnavailable = codingHarness("kadan", "Kadan", {
    installed: true,
    auth: { status: "unavailable", login_method: "local", message: "Download model" },
  });
  assert.equal(work.harnessMachineStatus(kadanUnavailable).label, "AI model needed");
  assert.equal(
    work.describeHarnessUnavailableOnMachine(kadanUnavailable, "Desk PC"),
    "Kadan on Desk PC: AI model needed.",
  );
  assert.equal(
    work.describeToolStep("run_subagents", { tasks: [{ id: "a" }, { id: "b" }] }),
    "Started 2 helpers",
  );
  assert.equal(
    work.describeToolStep("answer_subagents", { answers: [{ id: "a", answer: "yes" }] }),
    "Answered a helper",
  );
  assert.equal(work.describeToolStep("message_subagent", { id: "api" }), "Followed up with api");
  assert.equal(work.describeToolStep("cancel_subagent", { id: "ui" }), "Stopped ui");

  const turns = work.groupWorkTurns([
    {
      id: "u1",
      thread_id: "t1",
      run_id: "r1",
      position: 1,
      kind: "user_message",
      text: "Refactor module",
      data: {},
      created_at: "2026-12-04T00:00:00Z",
    },
    {
      id: "s1",
      thread_id: "t1",
      run_id: "r1",
      position: 2,
      kind: "status",
      text: "Started lead subagent 'lead_a' (wave 0).",
      data: {
        subagent: {
          id: "lead_a",
          parent_id: null,
          depth: 1,
          role: "lead",
          wave: 0,
          status: "waiting_for_parent",
          owned_paths: ["src/api"],
          depends_on: [],
          files_changed: ["src/api/routes.py"],
          question: "Keep legacy field?",
        },
      },
      created_at: "2026-12-04T00:00:01Z",
    },
    {
      id: "s2",
      thread_id: "t1",
      run_id: "r1",
      position: 3,
      kind: "status",
      text: "Answered subagent 'lead_a'.",
      data: {
        subagent: {
          id: "lead_a",
          depth: 1,
          role: "lead",
          wave: 0,
          status: "completed",
          answer: "Yes, keep it.",
          summary: "Updated routes cleanly.",
        },
      },
      created_at: "2026-12-04T00:00:02Z",
    },
    {
      id: "s3",
      thread_id: "t1",
      run_id: "r1",
      position: 4,
      kind: "status",
      text: "Completed researcher subagent 'res_1'.",
      data: {
        subagent: {
          id: "res_1",
          parent_id: "lead_a",
          depth: 2,
          role: "researcher",
          wave: 0,
          model: "inkling-2-mini-iq4-nl",
          status: "completed",
          summary: "Inspected schema.",
        },
      },
      created_at: "2026-12-04T00:00:03Z",
    },
  ]);
  assert.equal(turns.length, 1);
  assert.equal(turns[0].subagents.length, 2);
  assert.equal(turns[0].subagents[0].id, "lead_a");
  assert.equal(turns[0].subagents[0].status, "completed");
  assert.equal(turns[0].subagents[0].question, "Keep legacy field?");
  assert.equal(turns[0].subagents[0].answer, "Yes, keep it.");
  assert.deepEqual(Array.from(turns[0].subagents[0].filesChanged), ["src/api/routes.py"]);
  assert.equal(turns[0].subagents[1].depth, 2);
  assert.equal(turns[0].subagents[1].parentId, "lead_a");
  assert.equal(turns[0].subagents[1].model, "inkling-2-mini-iq4-nl");

  const deduped = work.dedupeLocalHarnesses([
    {
      id: "inkling",
      display_name: "Inkling",
      description: "Kadan Server model.",
      installed: true,
      auth: { status: "ready", login_method: "local", message: "Ready." },
      models: [{ id: "inkling-2-mini-iq4-nl", label: "Inkling 2 Mini" }],
      default_model: "inkling-2-mini-iq4-nl",
    },
    {
      id: "kadan",
      display_name: "Kadan",
      description: "Kadan Server model.",
      installed: true,
      auth: { status: "ready", login_method: "local", message: "Ready." },
      models: [{ id: "qwen4-35b-q4-engram-q8", label: "Qwen 4 35B" }],
      default_model: "qwen4-35b-q4-engram-q8",
    },
    {
      id: "codex",
      display_name: "Codex",
      description: "Codex.",
      installed: true,
      auth: { status: "ready", login_method: "browser", message: "Ready." },
      models: [{ id: "gpt-6.2-sol", label: "GPT-6.2 Sol" }],
      default_model: "gpt-6.2-sol",
    },
  ]);
  assert.equal(deduped.length, 2);
  assert.equal(deduped[0].id, "kadan");
  assert.equal(deduped[0].display_name, "Kadan");
  assert.deepEqual(
    Array.from(deduped[0].models.map((m) => m.id)),
    ["qwen4-35b-q4-engram-q8", "inkling-2-mini-iq4-nl"],
  );
  assert.equal(deduped[1].id, "codex");

  // Unavailable (offline) models render greyed out and cannot be selected in ModelPicker.
  let picked = null;
  const offlinePicker = loadModelPicker([true, "kadan", "", 0, new Set(), null, true]).default({
    harnesses: [
      {
        id: "kadan",
        display_name: "Kadan",
        description: "Kadan Server model.",
        installed: true,
        auth: { status: "ready", login_method: "local", message: "Ready." },
        default_model: "qwen4-35b-q4-engram-q8",
        models: [
          {
            id: "qwen4-35b-q4-engram-q8",
            label: "Qwen 4 35B",
            options: { reasoning_effort: ["none", "low", "high", "xhigh"] },
            available: true,
          },
          {
            id: "inkling-2-mini-iq4-nl",
            label: "Inkling 2 Mini",
            options: { reasoning_effort: ["minimal", "low", "medium", "high", "xhigh"] },
            available: false,
            unavailable_reason: "Offline",
          },
        ],
      },
    ],
    harnessId: "kadan",
    modelId: "qwen4-35b-q4-engram-q8",
    options: { reasoning_effort: "high" },
    onChange: (h, m) => {
      picked = `${h}:${m}`;
    },
  });
  const optionNodes = elements(offlinePicker).filter((n) => n.props?.role === "option");
  assert.equal(optionNodes.length, 2);
  assert.equal(optionNodes[0].props["aria-disabled"], false);
  assert.equal(optionNodes[1].props["aria-disabled"], true);
  assert.ok(String(optionNodes[1].props.className).includes("is-disabled"));
  assert.ok(textOf(optionNodes[1]).includes("Offline"));
  optionNodes[1].props.onClick();
  assert.equal(picked, null);
  optionNodes[0].props.onClick();
  assert.equal(picked, "kadan:qwen4-35b-q4-engram-q8");

  // When a thread's model (e.g. Qwen 4 35B) is temporarily absent from harnesses,
  // ModelPicker keeps showing Qwen 4 35B instead of silently displaying Inkling 2 Mini.
  const staleTree = loadModelPicker([false, "kadan", "", 0, new Set(), null, false]).default({
    harnesses: [
      {
        id: "kadan",
        display_name: "Kadan",
        description: "Kadan Server model.",
        installed: true,
        auth: { status: "ready", login_method: "local", message: "Ready." },
        default_model: "inkling-2-mini-iq4-nl",
        models: [
          {
            id: "inkling-2-mini-iq4-nl",
            label: "Inkling 2 Mini",
            options: { reasoning_effort: ["minimal", "low", "medium", "high", "xhigh"] },
            available: true,
          },
        ],
      },
    ],
    harnessId: "kadan",
    modelId: "qwen4-35b-q4-engram-q8",
    options: { reasoning_effort: "high" },
    onChange: () => {},
  });
  const staleTrigger = elements(staleTree).find((n) => n.type === "button" && n.props?.["aria-haspopup"] === "dialog");
  assert.ok(textOf(staleTrigger).includes("Qwen 4 35B"));
  assert.ok(!textOf(staleTrigger).includes("Inkling 2 Mini"));
  assert.ok(String(staleTrigger.props.className).includes("is-unavailable"));
});

test("turnChangeStats counts files and changed lines from file-change diffs", () => {
  const change = (id, path, text) => ({ id, kind: "file_change", text, data: { file_path: path } });
  const turn = {
    steps: [
      { items: [change("c1", "a.ts", "--- a/a.ts\n+++ b/a.ts\n-old\n+new\n+more"), { id: "t1", kind: "tool_call", text: "", data: {} }] },
      { items: [change("c2", "b.ts", "+added"), change("c3", "a.ts", "-gone")] },
    ],
  };
  assert.deepEqual(plain(work.turnChangeStats(turn)), { files: 2, added: 3, removed: 2 });
  assert.equal(work.turnChangeStats({ steps: [{ items: [] }] }), null);
});

test("a turn reports its total time", () => {
  const at = (iso) => ({ id: iso, kind: "tool_call", text: "", data: {}, created_at: iso });
  assert.equal(work.turnElapsedMs({ steps: [{ items: [at("2026-01-01T00:00:00Z")] }, { items: [at("2026-01-01T00:00:12Z")] }] }), 12000);
  assert.equal(work.turnElapsedMs({ steps: [{ items: [at("2026-01-01T00:00:00Z")] }] }), null);
});

test("steps report how long they took and a failing exit code", () => {
  const step = {
    items: [
      { id: "c", kind: "tool_call", text: "", data: {}, created_at: "2026-01-01T00:00:00.000Z" },
      { id: "r", kind: "tool_result", text: "", data: { exit_code: 1 }, created_at: "2026-01-01T00:00:04.200Z" },
    ],
  };
  assert.equal(work.stepDurationMs(step), 4200);
  assert.equal(work.formatStepDuration(4200), "4.2s");
  assert.equal(work.formatStepDuration(65_000), "1m 05s");
  assert.equal(work.stepExitCode(step), 1);
  assert.equal(work.stepDurationMs({ items: [step.items[0]] }), null);
});

test("destructive commands are flagged before they are approved", () => {
  assert.equal(work.destructiveCommandWarning("rm -rf build"), "Deletes files");
  assert.equal(work.destructiveCommandWarning("git reset --hard HEAD~1"), "Can't be undone");
  assert.equal(work.destructiveCommandWarning("npm test"), null);
});

test("unified orchestrator tools format cleanly with or without MCP prefixes and drop raw subagent status noise", () => {
  assert.equal(work.describeToolStep("list_capabilities", {}), "Checked available coding tools");
  assert.equal(
    work.describeToolStep("mcp__kadan_work__delegate_task", { title: "Say hello (Qwen 1)" }),
    "Started helper: Say hello (Qwen 1)",
  );
  assert.equal(work.describeToolStep("delegate_task", {}), "Started a helper");
  assert.equal(work.describeToolStep("kadan_work:task_status", { task_id: "x" }), "Checked helper progress");
  assert.equal(work.describeToolStep("mcp__kadan_work__message_task", { task_id: "x" }), "Messaged a helper");
  assert.equal(work.describeToolStep("cancel_task", { task_id: "x" }), "Stopped a helper");

  const turns = work.groupWorkTurns([
    {
      id: "u1",
      thread_id: "t1",
      run_id: "r1",
      position: 0,
      kind: "user_message",
      text: "Spin up 5 helpers",
      data: {},
      created_at: "2026-12-06T00:00:00Z",
    },
    {
      id: "s1",
      thread_id: "t1",
      run_id: "r1",
      position: 1,
      kind: "status",
      text: "Queued researcher subagent 'qwen1' (wave 0).",
      data: {},
      created_at: "2026-12-06T00:00:01Z",
    },
    {
      id: "s2",
      thread_id: "t1",
      run_id: "r1",
      position: 2,
      kind: "status",
      text: "Completed researcher subagent 'qwen1'.",
      data: {},
      created_at: "2026-12-06T00:00:02Z",
    },
  ]);
  assert.equal(turns.length, 1);
  assert.equal(turns[0].steps.length, 0);
});

test("WorkThreadView renders clickable subagent rows, nested breadcrumbs, and wakeup handoffs", () => {
  const renderTree = (detail, onOpenThread) => {
    const jsx = (type, props) => (typeof type === "function" ? type(props) : { type, props });
    let idx = 0;
    const states = { 0: detail, 1: slimHarnesses, 5: false };
    const WorkThreadView = loadTs("./WorkThreadView.tsx", {
      react: {
        useCallback: fn => fn,
        useEffect() {},
        useRef: current => ({ current }),
        useState: initial => {
          const i = idx++;
          const val = i in states ? states[i] : (typeof initial === "function" ? initial() : initial);
          return [val, () => {}];
        },
      },
      "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
      "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
      "./ConfirmDialog": { default: "ConfirmDialog" },
      "./FolderPickerDialog": { default: "FolderPickerDialog" },
      "./Markdown": { default: ({ children }) => ({ type: "md", props: { children } }) },
      "./ModelPicker": { default: () => null },
      "./ProviderIcon": { default: () => null },
      "./popover": { usePopover: () => "down" },
      "./appearance": { useAppearance: () => [{ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, () => {}] },
      "./ProjectPicker": { default: () => null },
      "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
      "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
      "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
      "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
      "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
      "./desktop": { isDesktopApp: () => false, pickDesktopFolder: async () => ({ path: null, cancelled: false, supported: false }) },
      "./work": { ...work, getWorkThreadDetail: async () => detail },
    }).default;
    return WorkThreadView({ threadId: detail.thread.id, onOpenThread, onChanged() {}, onDeleted() {} });
  };

  const opened = [];
  const baseThread = {
    id: "t-parent",
    client_request_id: null,
    project_id: "p1",
    title: "Parent task",
    harness: "claude",
    model: "claude-sonnet-4-6",
    model_options: { permission_mode: "full_auto" },
    run_status: "completed",
    bucket: "working",
    snoozed_until: null,
    origin_agent_key: null,
    origin_conversation_id: null,
    origin_run_id: null,
    harness_session_id: null,
    pending_requests: [],
    error: null,
    subagent_count: 2,
    active_subagent_count: 1,
    version: 1,
    created_at: "2026-12-06T00:00:00Z",
    updated_at: "2026-12-06T00:00:05Z",
  };
  const child1 = {
    ...baseThread,
    id: "t-child-1",
    title: "Qwen greeter",
    harness: "kadan",
    model: "qwen4-35b-q4-engram-q8",
    parent_thread_id: "t-parent",
    parent_run_id: "r1",
    subagent_role: "research",
    subagent_depth: 1,
    subagent_count: 0,
    active_subagent_count: 0,
    run_status: "completed",
  };
  const child2 = {
    ...baseThread,
    id: "t-child-2",
    title: "Inkling greeter",
    harness: "kadan",
    model: "inkling-2-mini-iq4-nl",
    parent_thread_id: "t-parent",
    parent_run_id: "r1",
    subagent_role: "research",
    subagent_depth: 1,
    subagent_count: 2,
    active_subagent_count: 1,
    run_status: "running",
  };

  const parentTree = renderTree(
    {
      thread: baseThread,
      project: { id: "p1", title: "Kadan", root_path: "/repo", version: 1, created_at: "2026-12-06T00:00:00Z", updated_at: "2026-12-06T00:00:00Z" },
      runs: [{ id: "r1", thread_id: "t-parent", ordinal: 1, mode: "send", prompt: "Test helpers", status: "completed", error: null, final_message: null, version: 1, created_at: "2026-12-06T00:00:00Z", updated_at: "2026-12-06T00:00:05Z" }],
      activity: [
        { id: "a1", thread_id: "t-parent", position: 0, run_id: "r1", kind: "user_message", text: "Test helpers", data: {}, created_at: "2026-12-06T00:00:00Z" },
        { id: "a2", thread_id: "t-parent", position: 1, run_id: "r2", kind: "user_message", text: "Subagent updates (2 completed):", data: { source: "subagent_wakeup" }, created_at: "2026-12-06T00:00:06Z" },
      ],
      children: [child1, child2],
      ancestors: [],
    },
    (id) => opened.push(id),
  );
  const parentNodes = elements(parentTree);
  const rows = parentNodes.filter((n) => n.type === "button" && String(n.props?.className ?? "").includes("work-subagent-row"));
  assert.equal(rows.length, 2);
  assert.ok(textOf(rows[0]).includes("Qwen greeter"));
  assert.ok(textOf(rows[0]).includes("Qwen 4 35B"));
  assert.ok(textOf(rows[1]).includes("Inkling greeter"));
  assert.ok(textOf(rows[1]).includes("2 nested"));
  rows[0].props.onClick();
  assert.deepEqual(opened, ["t-child-1"]);

  // Wakeup prompt renders as a collapsed handoff, not a user bubble.
  const handoffs = parentNodes.filter((n) => n.type === "details" && n.props?.className === "work-wakeup-handoff");
  assert.equal(handoffs.length, 1);
  assert.ok(textOf(handoffs[0]).includes("Helpers finished · resumed automatically"));

  // Waiting banner appears while active children are still running.
  const waiting = parentNodes.find((n) => n.props?.className === "work-helpers-waiting");
  assert.ok(waiting);
  assert.ok(textOf(waiting).includes("Waiting on 1 helper"));

  // Child view shows clickable breadcrumb back to parent.
  const childOpened = [];
  const childTree = renderTree(
    {
      thread: child1,
      project: { id: "p1", title: "Kadan", root_path: "/repo", version: 1, created_at: "2026-12-06T00:00:00Z", updated_at: "2026-12-06T00:00:00Z" },
      runs: [],
      activity: [],
      children: [],
      ancestors: [baseThread],
    },
    (id) => childOpened.push(id),
  );
  const crumbs = elements(childTree).filter((n) => n.type === "button" && n.props?.className === "work-breadcrumb-link");
  assert.equal(crumbs.length, 1);
  assert.ok(textOf(crumbs[0]).includes("Parent task"));
  crumbs[0].props.onClick();
  assert.deepEqual(childOpened, ["t-parent"]);
});
