import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const transpiledCache = new Map();

function load(file, modules = {}, globals = {}) {
  let source = transpiledCache.get(file);
  if (source === undefined) {
    source = ts.transpileModule(readFileSync(new URL(file, import.meta.url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022 },
    }).outputText;
    transpiledCache.set(file, source);
  }
  const exports = {};
  runInNewContext(source, { ...globals, exports, require: (name) => modules[name] ?? {} });
  return exports;
}

const settings = load("../hikari/api/settings.ts", { "../data/models": load("../hikari/data/models.ts") });
const abilities = load("./abilities.ts", { "../hikari/api/settings": settings });
const historyHelpers = load("./history.ts");
const problemJsx = (type, props) => ({ type, props });
const problemModule = load("../kadan/problem.ts");
const problemMessage = load("../kadan/ProblemMessage.tsx", {
  "./problem": problemModule,
  "lucide-react": { X: "X" },
  "react/jsx-runtime": { jsx: problemJsx, jsxs: problemJsx },
});

/** Render function components (such as ProblemMessage) so their markup can be searched. */
function expand(node) {
  if (!node || typeof node !== "object") return node;
  if (Array.isArray(node)) return node.map(expand);
  if (typeof node.type === "function") return expand(node.type(node.props));
  if (!node.props || !("children" in node.props)) return node;
  return { ...node, props: { ...node.props, children: expand(node.props.children) } };
}
const plain = (value) => JSON.parse(JSON.stringify(value));

const model = (status, extra = {}) => ({
  id: "m", display_name: "Model (experimental)", status, total_bytes: 0, estimated_bytes: 1000,
  downloaded_bytes: 0, error: null, ...extra,
});
const row = (id, m) => ({ capability: { id, label: id }, model: m });

const flushAsync = () => new Promise((resolve) => setImmediate(resolve));

function findNodes(node, predicate, results = []) {
  if (!node || typeof node !== "object") return results;
  if (Array.isArray(node)) {
    for (const child of node) findNodes(child, predicate, results);
    return results;
  }
  if (predicate(node)) results.push(node);
  if (node.props && "children" in node.props) findNodes(node.props.children, predicate, results);
  return results;
}

function textContent(node) {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(textContent).join("");
  if (typeof node === "object" && node.props && "children" in node.props) return textContent(node.props.children);
  return "";
}

test("buildDeleteMessagePayload forwards resource fields and keeps compaction/memory cursors valid", () => {
  const system = { id: "system", role: "system", content: "Instructions", created_at: "2026-01-01T00:00:00Z", resource_ids: [], attachment_ids: [], sources: [] };
  const first = { id: "first", role: "user", content: "Hi", created_at: "2026-01-01T00:01:00Z", resource_ids: [], attachment_ids: [], sources: [] };
  const second = { id: "second", role: "assistant", content: "Hello", created_at: "2026-01-01T00:02:00Z", resource_ids: [], attachment_ids: [], sources: [] };
  const baseChat = {
    id: "chat",
    kind: "conversation",
    title: "Chat",
    markdown: "",
    parent_id: null,
    tags: ["daily"],
    sources: [{ label: "Docs", url: "https://example.com" }],
    attachment_ids: ["att-1"],
    version: 3,
    messages: [system, first, second],
    compacted_summary: "Earlier summary",
    compacted_through_message_id: "first",
    compacted_at: "2026-01-01T00:05:00Z",
    memory_extracted_through_message_id: "second",
  };

  // Unrelated message deletion preserves all required fields and omits cursor fields.
  const unrelated = plain(historyHelpers.buildDeleteMessagePayload(
    { ...baseChat, compacted_through_message_id: "system", memory_extracted_through_message_id: "system" },
    "second",
  ));
  assert.deepEqual(unrelated, {
    expected_version: 3,
    kind: "conversation",
    title: "Chat",
    markdown: "",
    parent_id: null,
    tags: ["daily"],
    sources: [{ label: "Docs", url: "https://example.com" }],
    attachment_ids: ["att-1"],
    messages: [system, first],
  });

  // Deleting the compaction anchor shifts it to the preceding message.
  const shiftedCompaction = plain(historyHelpers.buildDeleteMessagePayload(baseChat, "first"));
  assert.equal(shiftedCompaction.compacted_summary, "Earlier summary");
  assert.equal(shiftedCompaction.compacted_through_message_id, "system");
  assert.equal(shiftedCompaction.compacted_at, "2026-01-01T00:05:00Z");
  assert.equal("memory_extracted_through_message_id" in shiftedCompaction, false);

  // Deleting the very first message clears compaction instead of leaving a dangling anchor.
  const clearedCompaction = plain(historyHelpers.buildDeleteMessagePayload(
    { ...baseChat, compacted_through_message_id: "system", memory_extracted_through_message_id: "system" },
    "system",
  ));
  assert.equal(clearedCompaction.compacted_summary, null);
  assert.equal(clearedCompaction.compacted_through_message_id, null);
  assert.equal(clearedCompaction.compacted_at, null);
  assert.equal(clearedCompaction.memory_extracted_through_message_id, null);

  // Deleting the memory extraction cursor shifts it to the preceding message.
  const shiftedMemory = plain(historyHelpers.buildDeleteMessagePayload(baseChat, "second"));
  assert.equal(shiftedMemory.memory_extracted_through_message_id, "first");
  assert.equal("compacted_through_message_id" in shiftedMemory, false);

  // Unknown message ID produces null so no spurious PUT is sent.
  assert.equal(historyHelpers.buildDeleteMessagePayload(baseChat, "missing"), null);
});

test("AgentHistory asks with the confirmation dialog before deleting and updates counts and empty state", async () => {
  const system = { id: "system", role: "system", content: "Instructions", created_at: "", resource_ids: [], attachment_ids: [], sources: [] };
  const first = { id: "first", role: "user", content: "Hi", created_at: "", resource_ids: [], attachment_ids: [], sources: [] };
  const second = { id: "second", role: "assistant", content: "Hello", created_at: "", resource_ids: [], attachment_ids: [], sources: [] };
  const original = {
    id: "chat", kind: "conversation", title: "Chat", markdown: "", parent_id: null,
    tags: [], sources: [], attachment_ids: [], version: 3, messages: [system, first, second],
  };
  const states = [original, 50, "", null, null, 0];
  let stateIndex = 0;
  let requests = [];
  let pending;
  const jsx = (type, props) => ({ type, props });
  const { default: AgentHistory } = load("./AgentHistory.tsx", {
    react: {
      useState: () => {
        const index = stateIndex++;
        return [states[index], (next) => { states[index] = typeof next === "function" ? next(states[index]) : next; }];
      },
      useEffect() {},
    },
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "../kadan/ConfirmDialog": { default: "ConfirmDialog" },
    "../kadan/ProblemMessage": problemMessage,
    "./history": historyHelpers,
    "./api": {
      formatWhen: () => "",
      storagePath: (key) => `/tsuchi/api/agents/${key}`,
      useAction: () => ({
        busy: false,
        error: "",
        setError() {},
        run: (work) => { pending = work(); return pending; },
      }),
      async sendJson(path, method, body) {
        requests.push({ path, method, body });
        return { ...states[0], version: states[0].version + 1, messages: body.messages };
      },
    },
  });

  const agent = { key: "mi", name: "Mi" };
  const render = () => {
    stateIndex = 0;
    return AgentHistory({ agent });
  };

  const dialogOf = (tree) => findNodes(tree, (n) => n.type === "ConfirmDialog")[0];

  // Clicking trash opens the confirmation dialog without sending a PUT yet.
  let tree = render();
  assert.equal(dialogOf(tree), undefined);
  const [firstDeleteIcon] = findNodes(tree, (n) => n.type === "button" && n.props["aria-label"] === "Delete message");
  firstDeleteIcon.props.onClick();
  assert.equal(requests.length, 0);

  // Closing the dialog sends nothing.
  tree = render();
  const dialog = dialogOf(tree);
  assert.equal(dialog.props.title, "Delete this message?");
  assert.equal(dialog.props.message, "This deletes it from your chat with Mi. This can't be undone.");
  assert.equal(dialog.props.confirm, "Delete");
  dialog.props.onClose();
  tree = render();
  assert.equal(dialogOf(tree), undefined);
  assert.equal(requests.length, 0);

  // Confirming Delete sends the PUT and updates the list and singular message count.
  findNodes(tree, (n) => n.type === "button" && n.props["aria-label"] === "Delete message")[0].props.onClick();
  tree = render();
  await dialogOf(tree).props.onConfirm();
  await flushAsync();

  assert.equal(requests.length, 1);
  assert.deepEqual(plain(requests[0]), {
    path: "/tsuchi/api/agents/mi/resources/chat",
    method: "PUT",
    body: {
      expected_version: 3,
      kind: "conversation",
      title: "Chat",
      markdown: "",
      parent_id: null,
      tags: [],
      sources: [],
      attachment_ids: [],
      messages: [system, second],
    },
  });
  tree = render();
  assert.match(textContent(tree), /1 message with Mi\./);

  // Deleting the last remaining visible message shows the empty chat state.
  findNodes(tree, (n) => n.type === "button" && n.props["aria-label"] === "Delete message")[0].props.onClick();
  tree = render();
  await dialogOf(tree).props.onConfirm();
  await flushAsync();
  tree = render();
  assert.match(textContent(tree), /No messages in this chat\./);
});

test("AgentHistory shows the problem with Try again on delete conflict and reloads when clicked", async () => {
  const first = { id: "first", role: "user", content: "Hi", created_at: "", resource_ids: [], attachment_ids: [], sources: [] };
  const original = {
    id: "chat", kind: "conversation", title: "Chat", markdown: "", parent_id: null,
    tags: [], sources: [], attachment_ids: [], version: 3, messages: [first],
  };
  const states = [original, 50, "", null, null, 0];
  let stateIndex = 0;
  let actionError = "";
  let pending;
  const jsx = (type, props) => ({ type, props });
  const { default: AgentHistory } = load("./AgentHistory.tsx", {
    react: {
      useState: () => {
        const index = stateIndex++;
        return [states[index], (next) => { states[index] = typeof next === "function" ? next(states[index]) : next; }];
      },
      useEffect() {},
    },
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "../kadan/ConfirmDialog": { default: "ConfirmDialog" },
    "../kadan/ProblemMessage": problemMessage,
    "./history": historyHelpers,
    "./api": {
      formatWhen: () => "",
      storagePath: (key) => `/tsuchi/api/agents/${key}`,
      useAction: () => ({
        busy: false,
        error: actionError,
        setError: (next) => { actionError = next; },
        run: (work) => {
          pending = work().catch((err) => {
            actionError = err;
            return undefined;
          });
          return pending;
        },
      }),
      async sendJson() {
        throw Object.assign(new Error("Resource version conflict"), { name: "ApiError", status: 409 });
      },
    },
  });

  const agent = { key: "mi", name: "Mi" };
  const render = () => {
    stateIndex = 0;
    return AgentHistory({ agent });
  };

  let tree = render();
  findNodes(tree, (n) => n.type === "button" && n.props["aria-label"] === "Delete message")[0].props.onClick();
  tree = render();
  await findNodes(tree, (n) => n.type === "ConfirmDialog")[0].props.onConfirm();
  await flushAsync();

  tree = expand(render());
  const [li] = findNodes(tree, (n) => n.type === "li");
  const [alert] = findNodes(li, (n) => n.props?.role === "alert");
  assert.ok(alert);
  assert.match(textContent(alert), /This item changed somewhere else\./);
  assert.match(textContent(findNodes(alert, (n) => n.type === "details")[0]), /^DetailsResource version conflict$/);
  const [reloadBtn] = findNodes(alert, (n) => n.type === "button" && textContent(n) === "Try again");
  assert.ok(reloadBtn);

  reloadBtn.props.onClick();
  assert.equal(actionError, "");
  assert.equal(states[5], 1);
});

test("abilities use plain names and states for each model's download", () => {
  const ready = abilities.toAbility(row("inkling-2-mini", model("complete")));
  assert.equal(ready.name, "Chat & thinking");
  assert.equal(ready.state, "ready");
  assert.equal(ready.modelName, "Model");

  const downloading = abilities.toAbility(row("flux.2-klein-4b", model("downloading", { total_bytes: 200, downloaded_bytes: 50 })));
  assert.equal(downloading.name, "Images");
  assert.equal(downloading.state, "downloading");
  assert.equal(downloading.progress, 25);

  assert.equal(abilities.toAbility(row("qwen3-asr-1.7b", model("not_downloaded"))).state, "needs_download");
  assert.equal(abilities.toAbility(row("qwen3-asr-1.7b", model("failed"))).state, "failed");
  assert.equal(abilities.toAbility(row("qwen3-asr-1.7b", model("downloading"))).state, "waiting");
  assert.equal(abilities.toAbility(row("flux.2-klein-4b", null)).state, "not_running");
});

test("the AI models summary says how many abilities are ready", () => {
  const list = (...states) => states.map((state) => ({ state }));
  assert.equal(abilities.modelsSummary(list("ready", "ready")).title, "Everything is ready");
  assert.equal(abilities.modelsSummary(list("ready", "ready")).tone, "ok");
  assert.equal(abilities.modelsSummary(list("ready", "downloading")).tone, "busy");
  assert.equal(abilities.modelsSummary(list("waiting")).title, "Downloading…");
  const missing = abilities.modelsSummary(list("ready", "needs_download"));
  assert.equal(missing.tone, "warn");
  assert.match(missing.detail, /1 of 2 abilities are ready/);
});

test("old /server addresses for moved pages open the matching Settings section", () => {
  const sections = load("../kadan/settings/sections.ts");
  const moved = load("./movedToSettings.ts", { "../kadan/settings/sections": sections });
  assert.equal(moved.movedSection("/server/models"), "ai-models");
  assert.equal(moved.movedSection("/server/models/extra"), "ai-models");
  assert.equal(moved.movedSection("/server/activity"), "advanced");
  assert.equal(moved.movedSection("/server/settings"), "advanced");
  assert.equal(moved.movedSection("/server/settings/"), "advanced");
  assert.equal(moved.movedSection("/server"), "your-agent");
  assert.equal(moved.movedSection("/server/"), "your-agent");
  assert.equal(moved.movedSection("/server/agent/memories"), null);
  assert.equal(moved.movedSection("/server/toString"), null);
  assert.equal(moved.settingsAddress("ai-models"), "/#settings/ai-models");
  assert.equal(moved.settingsAddress("advanced"), "/#settings/advanced");
});

test("/server has no Home page: its address and unknown ones open Settings › Your agent", () => {
  const sections = load("../kadan/settings/sections.ts");
  const moved = load("./movedToSettings.ts", { "../kadan/settings/sections": sections });
  const jsx = (type, props) => ({ type, props });
  let pathname = "/server";
  const app = load("./App.tsx", {
    react: { useState: (value) => [value, () => {}], useEffect() {} },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "react-router": { Navigate: "Navigate", Route: "Route", Routes: "Routes", useLocation: () => ({ pathname }), useNavigate: () => () => {} },
    "lucide-react": { Cpu: "Cpu", ExternalLink: "ExternalLink", SlidersHorizontal: "SlidersHorizontal" },
    "../kadan/PetContext": { PetContext: { Provider: "PetProvider" }, useAgentPet: () => null },
    "../kadan/pet": { agentHue: () => 0 },
    "./movedToSettings": moved,
  }, { window: { self: 1, top: 1 } });
  assert.deepEqual(plain(app.default()), { type: "Navigate", props: { to: "/#settings/your-agent", replace: true } });

  pathname = "/server/agent";
  const tree = app.default();
  const routes = findNodes(tree, (node) => node.type === "Route");
  assert.deepEqual(routes.map((route) => route.props.path), ["agent/*", "*"]);
  assert.deepEqual(plain(routes[1].props.element), { type: "Navigate", props: { to: "/#settings/your-agent", replace: true } });
  assert.equal(textContent(findNodes(tree, (node) => node.type === "nav")[0]).includes("Home"), false);
});

test("Activity and memory labels avoid technical terms", () => {
  const stub = new Proxy({}, { get: () => () => null });
  const activity = load("./Activity.tsx", { react: { useState: (v) => [v, () => {}] }, "react/jsx-runtime": stub, "./api": stub, "../kadan/ui": stub });
  assert.equal(activity.REQUEST_LABEL.LLM, "Chat reply");
  assert.equal(activity.REQUEST_LABEL.STT, "Dictation");
  assert.equal(activity.requestOutcome({ status: 200 }).label, "Done");
  assert.equal(activity.requestOutcome({ status: 503 }).label, "Failed");
  assert.equal(activity.duration(850), "850 ms");
  assert.equal(activity.duration(2400), "2.4 s");
  assert.equal(activity.duration(125000), "2 min 5 s");

  const meters = load("./MemoryMeters.tsx", { "react/jsx-runtime": stub, "./api": stub, "../kadan/ui": stub });
  assert.equal(meters.meterLabel("GPU 0 memory used"), "Graphics card 1 memory");
  assert.equal(meters.meterLabel("System RAM used"), "Computer memory");
});

/** Loads ThisComputer with fake hooks; `states` are the component's useState values in call order. */
function thisComputer(states, desktop = {}) {
  let index = 0;
  const jsx = (type, props) => ({ type, props });
  const module = load("./ThisComputer.tsx", {
    react: {
      useState: (initial) => {
        const slot = index++;
        if (!(slot in states)) states[slot] = initial;
        return [states[slot], (next) => { states[slot] = typeof next === "function" ? next(states[slot]) : next; }];
      },
      useEffect() {},
      useCallback: (f) => f,
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": { ChevronRight: "ChevronRight", FolderOpen: "FolderOpen" },
    "../kadan/desktop": desktop,
    "../kadan/computers": { folderBasename: (path) => path.split("/").filter(Boolean).pop() ?? path },
    "../kadan/ConfirmDialog": { default: "ConfirmDialog" },
    "../kadan/problem": problemModule,
    "../kadan/ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "../kadan/ui": { Button: "Button", Choice: "Choice", Loading: "Loading", Notice: "Notice", StatusPill: "StatusPill" },
  });
  return { module, render: (props) => { index = 0; return module.default(props); } };
}

const hostStatus = (overrides = {}) => ({
  mode: "host",
  status: {
    running: true,
    services: [
      { id: "api", label: "Main service", phase: "running", message: "" },
      { id: "runner", label: "Agent", phase: "running", message: "" },
      { id: "worker", label: "AI models", phase: "running", message: "" },
    ],
    server_local_url: "", worker_binary_found: true, python_runtime_found: true,
  },
  settings: { bind_all_interfaces: false, server_port: 8000, worker_token: "k", data_dir: "/home/me/Kadan", auto_start_server: true, launch_at_login: false },
  hardware: { hostname: "desk", lan_ip: null, cpu_cores: 8, total_ram_mb: 0, available_ram_mb: 0, gpus: [{ name: "RTX", total_vram_mb: 0, free_vram_mb: 0 }] },
  ...overrides,
});

test("Advanced on this computer summarizes Kadan in one line", () => {
  const { module } = thisComputer([]);
  const status = (running, ...phases) => ({ running, services: phases.map((phase) => ({ phase })) });
  assert.equal(module.hostSummary(status(true, "running", "running", "running")).label, "Kadan is running on this computer");
  assert.equal(module.hostSummary(status(true, "running", "starting", "stopped")).label, "Kadan is starting…");
  assert.equal(module.hostSummary(status(true, "running", "running", "stopped")).label, "Kadan is running (some parts stopped)");
  assert.equal(module.hostSummary(status(false, "stopped", "stopped", "stopped")).label, "Kadan is stopped");
  assert.equal(module.hostSummary(status(true, "running", "error", "running")).tone, "problem");
});

test("Advanced opens to one status line with Restart and keeps every control reachable", async () => {
  const calls = [];
  const states = [hostStatus(), "", "", 0, false];
  const { render } = thisComputer(states, {
    startHost: async () => { calls.push("start"); },
    stopHost: async () => { calls.push("stop"); },
    restartHostService: async (id) => { calls.push(`restart ${id}`); },
  });
  let tree = render({ troubleshooting: "extras" });
  const all = (node) => findNodes(node, () => true);
  const pill = findNodes(tree, (node) => node.type === "StatusPill")[0];
  assert.equal(textContent(pill), "Kadan is running on this computer");
  const restart = findNodes(tree, (node) => node.type === "Button" && textContent(node) === "Restart" && !node.props["aria-label"])[0];
  assert.equal(restart.props.variant, "primary");
  await restart.props.onClick();
  assert.deepEqual(calls, ["start"]);

  // The start-up choices are visible; troubleshooting and More options are collapsed components.
  const choices = findNodes(tree, (node) => typeof node.type === "function" && node.type.name === "StartupChoices")[0];
  const labels = all(choices.type(choices.props)).filter((node) => node.type === "label").map(textContent);
  assert.ok(labels.includes("Open Kadan when I sign in to this computer"));
  assert.ok(labels.includes("Start Kadan when I open the app"));
  const troubleshooting = findNodes(tree, (node) => typeof node.type === "function" && node.type.name === "Troubleshooting")[0];
  assert.ok(troubleshooting);
  assert.ok(JSON.stringify(troubleshooting.props.children).includes("extras"));

  // Stop asks first.
  const parts = findNodes(troubleshooting.props.children, (node) => typeof node.type === "function" && node.type.name === "Parts")[0];
  const partsTree = parts.type(parts.props);
  const stop = findNodes(partsTree, (node) => node.type === "Button" && textContent(node) === "Stop Kadan")[0];
  stop.props.onClick();
  tree = render({ troubleshooting: "extras" });
  const confirm = findNodes(tree, (node) => node.type === "ConfirmDialog")[0];
  assert.equal(confirm.props.title, "Stop Kadan?");
  assert.equal(confirm.props.confirm, "Stop");
  await confirm.props.onConfirm();
  assert.deepEqual(calls, ["start", "stop"]);

  const restartPart = findNodes(partsTree, (node) => node.props?.["aria-label"] === "Restart AI models")[0];
  await restartPart.props.onClick();
  assert.equal(calls.at(-1), "restart worker");
});

test("Parts of Kadan lets host users stop and start AI models independently", async () => {
  const calls = [];
  const runningHost = hostStatus();
  const { render } = thisComputer([runningHost, "", "", 0, false], {
    startHost: async (id) => { calls.push(`start ${id ?? "all"}`); },
    stopHost: async (id) => { calls.push(`stop ${id ?? "all"}`); },
    restartHostService: async (id) => { calls.push(`restart ${id}`); },
  });
  let tree = render({ troubleshooting: null });
  let troubleshooting = findNodes(tree, (node) => typeof node.type === "function" && node.type.name === "Troubleshooting")[0];
  let parts = findNodes(troubleshooting.props.children, (node) => typeof node.type === "function" && node.type.name === "Parts")[0];
  let partsTree = parts.type(parts.props);

  const stopModels = findNodes(partsTree, (node) => node.props?.["aria-label"] === "Stop AI models")[0];
  assert.ok(stopModels);
  await stopModels.props.onClick();
  assert.deepEqual(calls, ["stop worker"]);

  // Main service has no independent Stop button (Stop Kadan handles stopping all).
  assert.equal(findNodes(partsTree, (node) => node.props?.["aria-label"] === "Stop Main service").length, 0);

  // When AI models are stopped, Parts offers Start AI models.
  const stoppedWorkerHost = hostStatus({
    status: {
      ...runningHost.status,
      services: runningHost.status.services.map((s) => (s.id === "worker" ? { ...s, phase: "stopped" } : s)),
    },
  });
  const stoppedView = thisComputer([stoppedWorkerHost, "", "", 0, false], {
    startHost: async (id) => { calls.push(`start ${id ?? "all"}`); },
    stopHost: async (id) => { calls.push(`stop ${id ?? "all"}`); },
    restartHostService: async (id) => { calls.push(`restart ${id}`); },
  });
  tree = stoppedView.render({ troubleshooting: null });
  troubleshooting = findNodes(tree, (node) => typeof node.type === "function" && node.type.name === "Troubleshooting")[0];
  parts = findNodes(troubleshooting.props.children, (node) => typeof node.type === "function" && node.type.name === "Parts")[0];
  partsTree = parts.type(parts.props);

  const startModels = findNodes(partsTree, (node) => node.props?.["aria-label"] === "Start AI models")[0];
  assert.ok(startModels);
  await startModels.props.onClick();
  assert.deepEqual(calls, ["stop worker", "start worker"]);
});

test("Advanced explains in one sentence when Kadan runs on another computer", () => {
  let opened = false;
  const { render } = thisComputer([hostStatus({ mode: "connect" }), "", "", 0, false]);
  const tree = render({ troubleshooting: null, onOpenServerSettings: () => { opened = true; } });
  assert.ok(textContent(tree).includes("Kadan is running on another computer."));
  const change = findNodes(tree, (node) => node.type === "Button" && textContent(node) === "Change where Kadan runs")[0];
  change.props.onClick();
  assert.equal(opened, true);
});

test("Kadan names where it runs in plain words", () => {
  const stub = new Proxy({}, { get: () => () => null });
  const settings = load("../kadan/runLocation.ts", { "./desktop": stub });
  assert.equal(settings.runLocationLabel({ mode: "host", active_host: "http://10.0.0.2:8000" }), "This computer");
  assert.equal(settings.runLocationLabel({ mode: "connect", active_host: "http://10.0.0.2:8000" }), "Another computer");
  assert.equal(settings.runLocationLabel({ active_host: "http://10.0.0.2:8000" }), "This computer");
});

test("kadanPath and storagePath follow the active machine target for local and relayed agents", () => {
  const kadanApi = load("../kadan/api.ts");
  const serverApi = load("./api.ts", { "../kadan/api": kadanApi });

  kadanApi.setAgentApiTarget({ kind: "default" });
  assert.equal(serverApi.kadanPath("kadan"), "/kadan/api/agents/kadan");
  assert.equal(serverApi.storagePath("kadan"), "/tsuchi/api/agents/kadan");

  kadanApi.setAgentApiTarget({ kind: "local" });
  assert.equal(serverApi.kadanPath("kadan"), "/__kadan_local__/kadan/api/agents/kadan");
  assert.equal(serverApi.storagePath("kadan"), "/__kadan_local__/tsuchi/api/agents/kadan");

  const remoteId = "33333333-3333-4333-8333-333333333333";
  kadanApi.setAgentApiTarget({ kind: "relay", machineId: remoteId });
  assert.equal(
    serverApi.kadanPath("kadan"),
    `/kadan/api/network/agents/${remoteId}/relay/kadan/api/agents/kadan`,
  );
  assert.equal(
    serverApi.storagePath("kadan"),
    `/kadan/api/network/agents/${remoteId}/relay/tsuchi/api/agents/kadan`,
  );
  kadanApi.setAgentApiTarget({ kind: "default" });
});
