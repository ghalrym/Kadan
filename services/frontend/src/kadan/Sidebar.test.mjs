import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const workSource = ts.transpileModule(
  readFileSync(new URL("./work.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;

const workExports = {};
runInNewContext(workSource, {
  exports: workExports,
  require: name => {
    if (name === "./api") return { api: async () => null };
    throw new Error(`Unexpected import ${name}`);
  },
});

const routinesSource = ts.transpileModule(
  readFileSync(new URL("./routines.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;

const routinesExports = {};
runInNewContext(routinesSource, {
  exports: routinesExports,
  require: name => {
    if (name === "./api") return { agentPath: key => `/agents/${key}`, api: async () => null };
    throw new Error(`Unexpected import ${name}`);
  },
});

const sectionsSource = ts.transpileModule(
  readFileSync(new URL("./settings/sections.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;

const sectionsExports = {};
runInNewContext(sectionsSource, { exports: sectionsExports });

const labelsSource = ts.transpileModule(
  readFileSync(new URL("./sidebarLabels.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;
const labelsExports = {};
runInNewContext(labelsSource, { exports: labelsExports });

const regularChatSource = ts.transpileModule(
  readFileSync(new URL("./regularChat.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;
const regularChatExports = {};
runInNewContext(regularChatSource, {
  exports: regularChatExports,
  require: name => {
    if (name === "./api") return { agentPath: key => `/agents/${key}`, api: async () => null, ApiError: Error, resolveKadanApiUrl: path => `/kadan/api${path}` };
    throw new Error(`Unexpected import ${name}`);
  },
});

const source = ts.transpileModule(
  readFileSync(new URL("./Sidebar.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;

function renderSidebar(overrides = {}, stateOverrides = []) {
  const jsx = (type, props) => ({ type, props });
  let stateIndex = 0;
  const modules = {
    react: {
      useEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const idx = stateIndex++;
        const value = idx in stateOverrides
          ? stateOverrides[idx]
          : typeof initial === "function" ? initial() : initial;
        return [value, () => {}];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./Pet.tsx": { default: "Pet" },
    "./NetworkAgentPet": { default: "NetworkAgentPet" },
    "./PetAvatar": { ParticipantAvatar: "ParticipantAvatar", UserAvatar: "UserAvatar" },
    "./NavTile": { NavTile: "NavTile", SpaceItemTile: "SpaceItemTile" },
    "./PluginIcon": { default: "PluginIcon" },
    "./PetContext": { useAgentPet: () => null },
    "./groupChat": { isParticipantActive: p => p.enabled && p.revoked_at === null },
    "./ProviderIcon": { default: "ProviderIcon" },
    "./routines": routinesExports,
    "./regularChat": regularChatExports,
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./work": workExports,
    "./settings/sections": sectionsExports,
    "./sidebarLabels": labelsExports,
    "./ui": { Button: "Button" },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./SidebarPetStage": { default: "SidebarPetStage" },
  };
  const exports = {};
  runInNewContext(source, {
    exports,
    require: name => { assert.ok(name in modules, name); return modules[name]; },
  });
  return exports.default({
    agent: { key: "mi", name: "Mi" },
    profile: { display_name: "Andrew", pet: null, version: 1 },
    onProfile() {},
    groupChat: null,
    groupChatUnread: false,
    chatUnread: false,
    navPreviews: { recentSpace: [], plugins: [] },
    directChats: [],
    directUnread: new Set(),
    onOpenDirect() {},
    page: { name: "work-new", mode: "work" },
    status: {
      tsuchi: { state: "ready", message: "Connected" },
      hikari: { state: "ready", message: "Ready", model_id: "inkling-2-mini-iq4-nl" },
    },
    closeRef: { current: null },
    onClose() {},
    onOpenSettings() {},
    onRetry() {},
    onPage() {},
    desktopHost: "http://127.0.0.1:9000",
    onServerSettings() {},
    ...overrides,
  });
}

function elements(node) {
  if (!node || typeof node !== "object") return [];
  return [node, ...[node.props?.children, node.props?.actions, node.props?.action].flat(Infinity).flatMap(child => elements(child ?? null))];
}

function textOf(node) {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  return [node.props?.children, node.props?.actions, node.props?.action].flat(Infinity).map(textOf).join("");
}

test("sidebar opens chat from the Agents tab and Settings from the top nav, without multi-chat controls or Tsuchi/Hikari links", () => {
  const pages = [];
  const tree = renderSidebar({ onPage: name => pages.push(name), page: { name: "chat" }, sidebarMode: "agents" });
  const nodes = elements(tree);
  assert.equal(nodes.some(node => node.props?.to === "/tsuchi" || node.props?.to === "/hikari/settings"), false);
  const viewsNav = nodes.find(node => node.type === "nav" && node.props?.["aria-label"] === "Views");
  const agentsNav = nodes.find(node => node.type === "nav" && node.props?.["aria-label"] === "Agents");
  assert.deepEqual(
    elements(viewsNav).filter(node => node.type === "button").map(textOf),
    ["Space", "Sites", "Plugins", "Settings"],
  );
  assert.deepEqual(
    elements(agentsNav).filter(node => node.type === "button").map(textOf),
    ["Mi", "Group Chat"],
  );
  const agentRow = elements(agentsNav).find(node => node.type === "button");
  assert.ok(agentRow.props.className.includes("agent-link"));
  assert.ok(agentRow.props.className.includes("selected"));
  assert.equal(agentRow.props["aria-current"], "page");
  agentRow.props.onClick();
  assert.deepEqual(pages, ["chat"]);

  const trigger = nodes.find(node => typeof node.props?.className === "string" && node.props.className.includes("server-settings-trigger"));
  assert.equal(textOf(trigger), "Settings");
  assert.equal(trigger.props.title, undefined);
  assert.equal(nodes.some(node => node.props?.["aria-label"]?.includes?.("Refresh")), false);
  trigger.props.onClick();
  assert.deepEqual(pages, ["chat", "settings"]);
});

function settingsRowFor(status, overrides = {}) {
  const tree = renderSidebar({ status, ...overrides });
  return elements(tree).find(node => node.props?.className?.includes?.("sidebar-mobile-attention")) ?? tree;
}

test("the Settings button shows one plain line with the fix only when chat needs setting up", () => {
  const opened = [];
  const row = settingsRowFor(
    {
      tsuchi: { state: "ready", message: "Connected" },
      hikari: { state: "model_required", message: "Model needed", model_id: null, download_state: "not_downloaded" },
    },
    { onOpenSettings: section => opened.push(section), page: { name: "space" } },
  );
  const line = elements(row).find(node => node.props?.className === "sidebar-attention");
  assert.equal(line.props.role, "status");
  const button = elements(line).find(node => node.type === "button");
  assert.equal(textOf(button), "Set up chat");
  assert.equal(textOf(line), "Chat isn't ready yet.Set up chat");
  button.props.onClick();
  assert.deepEqual(opened, ["ai-models"]);
});

test("the agent chat shows its own setup step, so the Settings button stays quiet there", () => {
  const row = settingsRowFor({
    tsuchi: { state: "ready", message: "Connected" },
    hikari: { state: "model_required", message: "Model needed", model_id: null, download_state: "not_downloaded" },
  }, { page: { name: "chat" } });
  assert.equal(elements(row).some(node => node.props?.className === "sidebar-attention"), false);
});

test("the Settings button stays quiet while the chat model downloads", () => {
  const row = settingsRowFor({
    tsuchi: { state: "ready", message: "Connected" },
    hikari: { state: "model_required", message: "Downloading", model_id: null, download_state: "downloading" },
  }, { page: { name: "space" } });
  assert.equal(elements(row).some(node => node.props?.className === "sidebar-attention"), false);
});

test("the Settings button offers Try again when Kadan can't be reached", () => {
  let retried = 0;
  const row = settingsRowFor(
    {
      tsuchi: { state: "unavailable", message: "connection refused" },
      hikari: { state: "unavailable", message: "connection refused", model_id: null },
    },
    { onRetry: () => { retried += 1; } },
  );
  const line = elements(row).find(node => node.props?.className === "sidebar-attention");
  assert.equal(textOf(line), "Can't connect to Kadan.Try again");
  assert.equal(textOf(row).includes("connection refused"), false);
  elements(line).find(node => node.type === "button").props.onClick();
  assert.equal(retried, 1);
});

test("the Settings button shows no line while everything works or status is unknown", () => {
  for (const status of [null, {
    tsuchi: { state: "ready", message: "Connected" },
    hikari: { state: "ready", message: "Ready", model_id: "inkling-2-mini-iq4-nl" },
  }]) {
    const row = settingsRowFor(status);
    assert.equal(elements(row).some(node => node.props?.className === "sidebar-attention"), false);
  }
});

const workThreads = [
  {
    id: "t-default",
    project_id: "p1",
    title: "Fix auth",
    harness: "claude",
    bucket: "default",
    run_status: "waiting",
    snoozed_until: null,
    updated_at: new Date().toISOString(),
    pending_requests: [{ id: "p1", status: "pending" }],
  },
  {
    id: "t-working",
    project_id: "p1",
    title: "Refactor API",
    harness: "inkling",
    bucket: "working",
    run_status: "running",
    snoozed_until: null,
    updated_at: new Date().toISOString(),
    pending_requests: [],
  },
  {
    id: "t-snoozed",
    project_id: "p2",
    title: "Upgrade deps",
    harness: "codex",
    bucket: "snoozed",
    run_status: "completed",
    snoozed_until: new Date(Date.now() + 2 * 3600_000).toISOString(),
    updated_at: new Date().toISOString(),
    pending_requests: [],
  },
  {
    id: "t-settled",
    project_id: "p2",
    title: "Ship v1 docs",
    harness: "codex",
    bucket: "settled",
    run_status: "completed",
    snoozed_until: null,
    updated_at: new Date().toISOString(),
    pending_requests: [],
  },
];
const workProjects = [
  { id: "p1", title: "Kadan", root_path: "/repo/kadan" },
  { id: "p2", title: "ghalrym/Docs", root_path: "/repo/docs" },
];

test("sidebar task list shows active tasks with In progress, Later and Done sections", () => {
  const opened = [];
  const unsettled = [];
  const woken = [];
  const settled = [];
  // State order: query, shelves, settledLimit, projects
  const tree = renderSidebar(
    {
      workThreads,
      onOpenWorkThread: id => opened.push(id),
      onSettleWorkThread: id => settled.push(id),
      onUnsettleWorkThread: id => unsettled.push(id),
      onWakeWorkThread: id => woken.push(id),
    },
    ["", { working: true, snoozed: true, settled: true }, 25, workProjects],
  );
  const nodes = elements(tree);
  const buckets = nodes.filter(node => node.props?.["data-bucket"]);
  assert.deepEqual(
    buckets.map(b => b.props["data-bucket"]),
    ["default", "working", "snoozed", "settled"],
  );

  const defaultText = textOf(buckets[0]);
  assert.ok(defaultText.includes("Fix auth"));
  assert.ok(defaultText.includes("Kadan"));
  // Status is a dot whose words are its tooltip, never extra text in the row.
  assert.equal(defaultText.includes("Needs input"), false);
  assert.equal(defaultText.includes("KA"), false);
  const status = elements(buckets[0]).find(n => n.props?.className?.startsWith?.("work-row-status"));
  assert.equal(status.props["aria-label"], "Needs input");

  const shelfToggles = nodes.filter(n => n.props?.className === "work-shelf-toggle");
  assert.deepEqual(shelfToggles.map(n => textOf(n)), ["In progress1", "Later1", "Done1"]);

  assert.ok(textOf(buckets[1]).includes("Refactor API"));
  assert.ok(textOf(buckets[2]).includes("Upgrade deps"));
  assert.ok(textOf(buckets[2]).includes("Back in 2 hours"));
  assert.ok(textOf(buckets[3]).includes("Ship v1 docs"));

  const rowMenu = (bucket, title) =>
    elements(bucket).find(n => typeof n.type === "function" && n.props?.title === title);

  const doneMenu = rowMenu(buckets[0], "Fix auth");
  assert.equal(doneMenu.props.label, "Mark done");
  doneMenu.props.onSelect();
  assert.deepEqual(settled, ["t-default"]);

  const laterMenu = rowMenu(buckets[2], "Upgrade deps");
  assert.equal(laterMenu.props.label, "Bring back now");
  laterMenu.props.onSelect();
  assert.deepEqual(woken, ["t-snoozed"]);

  const reopenMenu = rowMenu(buckets[3], "Ship v1 docs");
  assert.equal(reopenMenu.props.label, "Reopen");
  reopenMenu.props.onSelect();
  assert.deepEqual(unsettled, ["t-settled"]);
  assert.equal(rowMenu(buckets[1], "Refactor API"), undefined, "running tasks have no row menu");

  const openWorking = elements(buckets[1]).find(n => n.props?.className === "chat-row-open");
  openWorking.props.onClick();
  assert.deepEqual(opened, ["t-working"]);
});

test("sidebar collapses Later and Done by default, hides empty shelves, and searches every bucket", () => {
  const collapsed = renderSidebar(
    { workThreads: workThreads.filter(t => t.bucket !== "working") },
    ["", { working: true, snoozed: false, settled: false }, 25, workProjects],
  );
  const shelves = elements(collapsed).filter(n => n.props?.className === "work-shelf");
  assert.deepEqual(shelves.map(s => s.props["data-bucket"]), ["snoozed", "settled"]);
  assert.ok(!textOf(collapsed).includes("Upgrade deps"));
  assert.ok(!textOf(collapsed).includes("Ship v1 docs"));

  const searched = renderSidebar(
    { workThreads },
    ["docs", { working: true, snoozed: false, settled: false }, 25, workProjects],
  );
  const text = textOf(searched);
  assert.ok(text.includes("Ship v1 docs"));
  assert.ok(text.includes("Upgrade deps"), "project title matches reveal collapsed shelves");
  assert.ok(!text.includes("Fix auth"));
  assert.ok(text.includes("No tasks found"));
});

test("Group Chat row in Agents tab uses one icon, counts members, and flags unread messages", () => {
  const pages = [];
  const member = (handle, extra = {}) => ({
    handle, kind: "external_agent", agent_key: null, pet: null, enabled: true, revoked_at: null, ...extra,
  });
  const tree = renderSidebar({
    sidebarMode: "agents",
    onPage: name => pages.push(name),
    groupChatUnread: true,
    chatUnread: true,
    groupChat: {
      latestSeq: 9,
      participants: [
        member("mi", { kind: "kadan_agent", agent_key: "mi" }),
        member("dot"),
        member("sol"),
        member("gone", { revoked_at: "2026-11-27T12:00:00Z", enabled: false }),
      ],
    },
  });
  const nodes = elements(tree);
  const row = nodes.find(node => node.type === "button" && node.props?.className?.includes("group-chat-link"));
  const rowNodes = elements(row);
  // One clear group icon instead of tiny overlapping avatars, plus how many are in the chat.
  assert.equal(rowNodes.filter(node => node.type === "ParticipantAvatar").length, 0);
  assert.ok(rowNodes.some(node => node.type === "NavTile"));
  assert.ok(textOf(row).includes("4"));
  assert.ok(rowNodes.some(node => node.props?.className === "unread-dot"));
  row.props.onClick();
  assert.deepEqual(pages, ["group-chat"]);

  const agentRow = nodes.find(node => node.type === "button" && node.props?.className?.includes("agent-link"));
  assert.ok(elements(agentRow).some(node => node.props?.className === "unread-dot"));
});

test("Space and Plugins rows each show one icon, with the plugin count and a trouble dot", () => {
  const row = (nodes, label) => nodes.find(node => node.type === "button" && node.props?.className?.includes("rich-nav-link") && textOf(node).startsWith(label));
  const server = (id, status = "connected") => ({ id, preset: "custom", name: id, enabled: true, status });
  const nodes = elements(renderSidebar({
    navPreviews: {
      recentSpace: [{ id: "a", type: "image" }, { id: "b", type: "page" }],
      plugins: [server("one"), server("two"), server("three", "error"), server("four")],
    },
  }));
  for (const label of ["Space", "Plugins"]) {
    assert.equal(elements(row(nodes, label)).filter(node => node.type === "NavTile").length, 1);
  }
  const plugins = row(nodes, "Plugins");
  assert.ok(textOf(plugins).includes("4"));
  assert.ok(elements(plugins).some(node => node.props?.className === "unread-dot warn"));
});

test("Sites sidebar tile uses a distinct vibrant hue, shows the site count badge, and opens Sites", () => {
  const pages = [];
  const row = (nodes, label) =>
    nodes.find(node => node.type === "button" && node.props?.className?.includes("rich-nav-link") && textOf(node).startsWith(label));
  const tree = renderSidebar({
    page: { name: "sites" },
    onPage: name => pages.push(name),
    navPreviews: {
      plugins: [],
      sites: [
        { id: "site-1", slug: "habits", title: "Habit Tracker" },
        { id: "site-2", slug: "budget", title: "Budget" },
      ],
    },
  });
  const nodes = elements(tree);
  const spaceTile = elements(row(nodes, "Space")).find(node => node.type === "NavTile");
  const sitesRow = row(nodes, "Sites");
  const sitesTile = elements(sitesRow).find(node => node.type === "NavTile");
  const pluginsTile = elements(row(nodes, "Plugins")).find(node => node.type === "NavTile");
  const settingsTile = elements(row(nodes, "Settings")).find(node => node.type === "NavTile");

  assert.ok(sitesRow);
  assert.ok(sitesTile);
  assert.equal(sitesRow.props["aria-current"], "page");
  assert.ok(sitesRow.props.className.includes("selected"));
  assert.equal(textOf(sitesRow), "Sites2");
  assert.notEqual(sitesTile.props.hue, spaceTile.props.hue);
  assert.notEqual(sitesTile.props.hue, pluginsTile.props.hue);
  assert.notEqual(sitesTile.props.hue, settingsTile.props.hue);
  assert.equal(sitesTile.props.children.type, "Globe");

  sitesRow.props.onClick();
  assert.deepEqual(pages, ["sites"]);
});

test("private chats with external agents appear in Agents, open on click and show unread dots", () => {
  const opened = [];
  const chat = (id, name) => ({ participant: { id, handle: id, display_name: name, kind: "external_agent", pet: null }, room_id: null, latest_seq: 0, last_message_at: null });
  const nodes = elements(renderSidebar({
    sidebarMode: "agents",
    page: { name: "direct", participantId: "sol" },
    directChats: [chat("dot", "Dot"), chat("sol", "Sol")],
    directUnread: new Set(["dot"]),
    onOpenDirect: id => opened.push(id),
  }));
  const agentsNav = nodes.find(node => node.type === "nav" && node.props?.["aria-label"] === "Agents");
  const buttons = elements(agentsNav).filter(node => node.type === "button");
  assert.deepEqual(buttons.map(textOf), ["Mi", "Dot", "Sol", "Group Chat"]);
  assert.ok(elements(buttons[1]).some(node => node.props?.className === "unread-dot"));
  assert.equal(elements(buttons[2]).some(node => node.props?.className === "unread-dot"), false);
  assert.ok(buttons[2].props.className.includes("selected"));
  assert.equal(buttons[0].props.className.includes("selected"), false);
  buttons[1].props.onClick();
  assert.deepEqual(opened, ["dot"]);
});

const sampleRoutines = [
  {
    id: "r-upcoming-fuzzy",
    agent_key: "mi",
    title: "Morning inbox check",
    instructions: "Check unread mail and summarize.",
    schedule: { kind: "recurring_fuzzy", cadence: "daily", time_of_day: "08:00", jitter_minutes: 10 },
    schedule_summary: "Daily at 8:00 AM (±10m)",
    only_when_idle: false,
    next_run_at: new Date(Date.now() + 42 * 60_000).toISOString(),
    next_run_local: "2026-11-29T14:35:00-05:00",
    bucket: "upcoming",
    last_run_at: null,
    version: 1,
    created_at: "2026-11-29T10:00:00Z",
    updated_at: "2026-11-29T10:00:00Z",
  },
  {
    id: "r-later",
    agent_key: "mi",
    title: "Monthly budget review",
    instructions: "Review monthly spending.",
    schedule: { kind: "recurring_fixed", cadence: "monthly", day_of_month: 15, time_of_day: "09:00" },
    schedule_summary: "Monthly (day 15) at 9:00 AM",
    only_when_idle: true,
    next_run_at: new Date(Date.now() + 10 * 86_400_000).toISOString(),
    next_run_local: "2026-12-09T09:00:00-05:00",
    bucket: "later",
    last_run_at: null,
    version: 1,
    created_at: "2026-11-29T10:00:00Z",
    updated_at: "2026-11-29T10:00:00Z",
  },
];

const sampleRunningRuns = [
  {
    id: "run-active",
    source: "heartbeat",
    routine_id: null,
    routine_title_snapshot: "Heartbeat check",
    trigger_reason: "heartbeat",
    scheduled_for: null,
    status: "running",
    error: null,
    error_seen_at: null,
    posted_to_primary_chat: false,
    primary_chat_message_ids: [],
    started_at: new Date().toISOString(),
    finished_at: null,
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  },
];

const sampleSettledRuns = [
  {
    id: "run-failed",
    source: "routine",
    routine_id: "r-upcoming-fuzzy",
    routine_title_snapshot: "Morning inbox check",
    trigger_reason: "scheduled",
    scheduled_for: "2026-11-29T13:00:00Z",
    status: "failed",
    error: "Local storage was briefly unavailable.",
    error_seen_at: null,
    posted_to_primary_chat: false,
    primary_chat_message_ids: [],
    started_at: "2026-11-29T13:00:00Z",
    finished_at: "2026-11-29T13:01:00Z",
    created_at: "2026-11-29T13:00:00Z",
    updated_at: "2026-11-29T13:01:00Z",
  },
  {
    id: "run-done",
    source: "heartbeat",
    routine_id: null,
    routine_title_snapshot: "Quiet check-in",
    trigger_reason: "heartbeat",
    scheduled_for: null,
    status: "completed",
    error: null,
    error_seen_at: null,
    posted_to_primary_chat: true,
    primary_chat_message_ids: ["m1"],
    started_at: "2026-11-29T12:00:00Z",
    finished_at: "2026-11-29T12:00:20Z",
    created_at: "2026-11-29T12:00:00Z",
    updated_at: "2026-11-29T12:00:20Z",
  },
];

test("sidebar shows Tasks/Routines toggle with unread failed dot and renders Running, Today or tomorrow, After tomorrow, and Past runs buckets", () => {
  const modeChanges = [];
  const openedRoutines = [];
  const openedRuns = [];
  let loadedMore = 0;

  // In Threads mode, unread failed count shows an error dot on the Routines tab.
  const threadsTree = renderSidebar({
    sidebarMode: "threads",
    unreadFailedRoutineRuns: 2,
    onSidebarModeChange: m => modeChanges.push(m),
  });
  const tabs = elements(threadsTree).filter(n => n.props?.role === "tab");
  assert.deepEqual(tabs.map(t => textOf(t)), ["Agents", "Chats", "Tasks", "Routines"]);
  assert.equal(tabs[0].props["aria-selected"], false);
  assert.equal(tabs[1].props["aria-selected"], false);
  assert.equal(tabs[2].props["aria-selected"], true);
  assert.equal(tabs[3].props["aria-selected"], false);
  assert.ok(elements(tabs[3]).some(n => n.props?.className === "routine-error-dot"));
  tabs[3].props.onClick();
  assert.deepEqual(modeChanges, ["routines"]);
  tabs[1].props.onClick();
  assert.deepEqual(modeChanges, ["routines", "chats"]);

  // In Routines mode with Settled expanded: Running, Upcoming, Later, Settled with error badge and Show more.
  const routinesTree = renderSidebar(
    {
      sidebarMode: "routines",
      routines: sampleRoutines,
      runningRoutineRuns: sampleRunningRuns,
      settledRoutineRuns: sampleSettledRuns,
      settledRoutineRunsTotal: 4,
      settledRoutineRunsHasMore: true,
      unreadFailedRoutineRuns: 1,
      onOpenRoutine: id => openedRoutines.push(id),
      onOpenRoutineRun: id => openedRuns.push(id),
      onLoadMoreSettledRuns: () => { loadedMore++; },
    },
    ["", { working: true, snoozed: false, settled: false }, 25, [], "routines", { running: true, settled: true }],
  );
  const nodes = elements(routinesTree);
  const routineBuckets = nodes.filter(n => n.props?.["data-routine-bucket"]);
  assert.deepEqual(
    routineBuckets.map(b => b.props["data-routine-bucket"]),
    ["running", "upcoming", "later", "settled"],
  );
  assert.ok(textOf(routineBuckets[0]).includes("Heartbeat check"));
  assert.ok(textOf(routineBuckets[0]).includes("Running"));
  assert.ok(textOf(routineBuckets[1]).includes("Morning inbox check"));
  assert.ok(textOf(routineBuckets[1]).includes("In about 42 min"), "fuzzy routines say about");
  assert.ok(elements(routineBuckets[1]).some(n => n.props?.["aria-label"] === "Repeating"));
  const whenNode = elements(routineBuckets[1]).find(n => n.props?.className?.includes?.("routine-row-when"));
  assert.equal(whenNode.props.title, "Every day around 8:00 AM");
  assert.ok(textOf(routineBuckets[2]).includes("Monthly budget review"));
  assert.ok(textOf(routineBuckets[3]).includes("Past runs4"));
  assert.ok(elements(routineBuckets[3]).some(n => n.props?.className === "routine-run-error-badge"));

  elements(routineBuckets[1]).find(n => n.props?.className === "chat-row-open").props.onClick();
  assert.deepEqual(openedRoutines, ["r-upcoming-fuzzy"]);
  elements(routineBuckets[0]).find(n => n.props?.className === "chat-row-open").props.onClick();
  assert.deepEqual(openedRuns, ["run-active"]);
  elements(routineBuckets[3]).find(n => n.props?.className === "work-show-more").props.onClick();
  assert.equal(loadedMore, 1);
});

test("sidebar Routines mode searches across routines and reveals matching past runs, and pulses agent pet on heartbeat", () => {
  const searched = renderSidebar(
    {
      sidebarMode: "routines",
      routines: sampleRoutines,
      runningRoutineRuns: [],
      settledRoutineRuns: sampleSettledRuns,
      settledRoutineRunsTotal: 2,
      heartbeatPulsing: true,
    },
    ["quiet", { working: true, snoozed: false, settled: false }, 25, [], "routines", { running: true, settled: false }],
  );
  const nodes = elements(searched);
  const searchInput = nodes.find(n => n.type === "input" && n.props?.type === "search");
  assert.equal(searchInput.props.placeholder, "Search routines");
  const text = textOf(searched);
  assert.ok(text.includes("Quiet check-in"), "search expands Past runs for matching runs");
  assert.ok(!text.includes("Monthly budget review"));
  const petStage = nodes.find(n => n.type === "SidebarPetStage");
  assert.equal(petStage.props.heartbeatPulsing, true, "sidebar pet stage receives heartbeat pulse");
});

test("sidebar routine row tooltips use plain language for once_exact instead of raw ISO or IANA timezone strings", () => {
  const onceRoutine = {
    id: "r-once-exact",
    agent_key: "mi",
    title: "Dentist reminder",
    instructions: "Remind me about dentist.",
    schedule: { kind: "once_exact", local_datetime: "2026-12-01T20:00", timezone: "America/New_York" },
    schedule_summary: "Once at 2026-12-01T20:00 (America/New_York)",
    only_when_idle: false,
    next_run_at: new Date(Date.now() + 2 * 86_400_000).toISOString(),
    next_run_local: "2026-12-01T20:00:00-05:00",
    bucket: "later",
    last_run_at: null,
    version: 1,
    created_at: "2026-11-29T10:00:00Z",
    updated_at: "2026-11-29T10:00:00Z",
  };
  const tree = renderSidebar(
    { sidebarMode: "routines", routines: [onceRoutine] },
    ["", { working: true, snoozed: false, settled: false }, 25, [], "routines", { running: true, settled: false }],
  );
  const whenNode = elements(tree).find(n => n.props?.className?.includes?.("routine-row-when"));
  assert.match(whenNode.props.title, /^Once, .+ at 8:00 PM$/);
  assert.equal(whenNode.props.title.includes("2026-12-01T"), false);
  assert.equal(whenNode.props.title.includes("America/New_York"), false);
});


test("sidebar shows Project · Computer labels and offline indicator only when 2+ computers exist, and searches by computer name", () => {
  const threads = [
    {
      id: "t-host",
      project_id: "p-1",
      machine_id: "m-1",
      machine_name: "Omarchy Desktop",
      machine_online: true,
      title: "Build server API",
      harness: "inkling",
      bucket: "default",
      run_status: "completed",
      pending_requests: [],
      updated_at: new Date().toISOString(),
    },
    {
      id: "t-laptop",
      project_id: "p-2",
      machine_id: "m-2",
      machine_name: "Work Laptop",
      machine_online: false,
      title: "Fix tray icon",
      harness: "codex",
      bucket: "default",
      run_status: "completed",
      pending_requests: [],
      updated_at: new Date().toISOString(),
    },
  ];
  const projects = [
    { id: "p-1", title: "Kadan", machine_id: "m-1", machine_name: "Omarchy Desktop", machine_online: true },
    { id: "p-2", title: "Kadan", machine_id: "m-2", machine_name: "Work Laptop", machine_online: false },
  ];
  const defaultShelves = { working: true, snoozed: false, settled: false };
  // State order: query, shelves, settledLimit, projects
  const multiTree = renderSidebar(
    { workThreads: threads, workMachinesCount: 2 },
    ["", defaultShelves, 25, projects],
  );
  const multiText = textOf(multiTree);
  assert.ok(multiText.includes("Kadan · Omarchy Desktop"));
  assert.ok(multiText.includes("Kadan · Work Laptop"));
  assert.ok(elements(multiTree).some(n => n.props?.["aria-label"] === "Work Laptop is offline."));

  // Searching by computer name filters down to matching computer's thread
  const filteredTree = renderSidebar(
    { workThreads: threads, workMachinesCount: 2 },
    ["laptop", defaultShelves, 25, projects],
  );
  const filteredText = textOf(filteredTree);
  assert.ok(filteredText.includes("Fix tray icon"));
  assert.ok(!filteredText.includes("Build server API"));

  // Single-computer view stays uncluttered without "· Computer"
  const singleTree = renderSidebar(
    { workThreads: [threads[0]], workMachinesCount: 1 },
    ["", defaultShelves, 25, [projects[0]]],
  );
  const singleText = textOf(singleTree);
  assert.ok(singleText.includes("Kadan"));
  assert.ok(!singleText.includes("Kadan · Omarchy Desktop"));
});

test("sidebar New button is labelled for the list it creates and search sits with that list", () => {
  const created = [];
  const tasksTree = renderSidebar({ sidebarMode: "threads", onNewWorkThread: mode => created.push(mode) });
  const findNew = tree => elements(tree).find(n => n.type === "Button");
  const findSearch = tree => elements(tree).find(n => n.type === "input" && n.props?.type === "search");
  const newTask = findNew(tasksTree);
  assert.equal(newTask.props["aria-label"], "New task");
  newTask.props.onClick();
  assert.equal(findSearch(tasksTree).props["aria-label"], "Search tasks");

  const routinesTree = renderSidebar({ sidebarMode: "routines", onNewWorkThread: mode => created.push(mode) });
  const newRoutine = findNew(routinesTree);
  assert.equal(newRoutine.props["aria-label"], "New routine");
  newRoutine.props.onClick();
  assert.deepEqual(created, ["work", "routine"]);

  // Search and the + button share one row under the Tasks / Routines toggle, right above the list.
  const top = [tasksTree.props.children].flat(Infinity).flatMap(node => node?.type === undefined || typeof node?.type === "string" && node.type !== "Fragment" ? [node] : [node, ...[node?.props?.children].flat(Infinity)]);
  const order = top.map(node => node?.props?.className ?? node?.type);
  const bar = order.indexOf("sidebar-mode-bar");
  assert.ok(bar >= 0);
  assert.equal(order[bar + 1], "sidebar-search-row");
});

test("the agent's screens show the Tasks | Routines pill with Tasks selected and the task list beneath", () => {
  const modes = [];
  const thread = { id: "t1", title: "Fix bug", harness: "codex", project_id: "p1", run_status: "running", bucket: "working", pending_requests: [], updated_at: "2026-01-01T00:00:00Z" };
  for (const name of ["chat", "group-chat", "space", "plugins", "settings"]) {
    const tree = renderSidebar({ page: { name }, workThreads: [thread], onSidebarModeChange: mode => modes.push(mode) });
    const nodes = elements(tree);
    assert.ok(nodes.some(node => node.props?.className === "sidebar-mode-bar"), name);
    const tabs = nodes.filter(node => node.props?.role === "tab");
    assert.deepEqual(tabs.map(tab => tab.props["aria-selected"]), [false, false, true, false], name);
    assert.ok(textOf(tree).includes("Fix bug"), name);
    // No unselected launcher pill anywhere.
    assert.equal(nodes.some(node => node.type === "nav" && node.props?.["aria-label"] === "Tasks and routines"), false, name);
  }
});

test("a failed first load of tasks shows only the problem with Try again, never No tasks yet", () => {
  const retries = [];
  const problem = Object.assign(new Error("offline"), { status: 0 });
  const nodes = elements(renderSidebar({ tasksLoaded: false, tasksProblem: problem, onRetry: () => retries.push(true) }));
  const tasks = nodes.find(node => node.props?.["aria-label"] === "Tasks");
  const message = elements(tasks).find(node => node.type === "ProblemMessage");
  assert.equal(message.props.error, problem);
  message.props.onRetry();
  assert.deepEqual(retries, [true]);
  assert.equal(textOf(tasks).includes("No tasks yet"), false);
  assert.equal(textOf(tasks).includes("Done"), false);
});

test("tasks that loaded empty still say No tasks yet", () => {
  const nodes = elements(renderSidebar({ tasksLoaded: true, tasksProblem: "", workThreads: [] }));
  const tasks = nodes.find(node => node.props?.["aria-label"] === "Tasks");
  assert.ok(textOf(tasks).includes("No tasks yet"));
  assert.equal(elements(tasks).some(node => node.type === "ProblemMessage"), false);
});

test("a failed first load of routines shows only the problem, never No routines yet", () => {
  const problem = Object.assign(new Error("offline"), { status: 0 });
  const nodes = elements(renderSidebar({ sidebarMode: "routines", routinesLoaded: false, routinesProblem: problem }));
  const routines = nodes.find(node => node.props?.["aria-label"] === "Routines");
  assert.equal(elements(routines).find(node => node.type === "ProblemMessage").props.error, problem);
  assert.equal(textOf(routines).includes("No routines yet"), false);
  assert.equal(textOf(routines).includes("Past runs"), false);
});

test("routines that loaded empty still say No routines yet", () => {
  const nodes = elements(renderSidebar({ sidebarMode: "routines", routinesLoaded: true, routines: [] }));
  const routines = nodes.find(node => node.props?.["aria-label"] === "Routines");
  assert.ok(textOf(routines).includes("No routines yet"));
});

test("disconnected sidebar shows main agent as Not connected, keeps New task enabled, and offers Sign in when auth_required", () => {
  let signIns = 0;
  const pages = [];
  const agentsTree = renderSidebar({
    sidebarMode: "agents",
    agent: null,
    status: null,
    rememberedAgentName: "Mi",
    serverConnection: { state: "disconnected", retry() {}, openSignIn() { signIns += 1; } },
    onPage: name => pages.push(name),
  });
  const agentsNav = elements(agentsTree).find(node => node.type === "nav" && node.props?.["aria-label"] === "Agents");
  const navButtons = elements(agentsNav).filter(node => node.type === "button");
  assert.equal(textOf(navButtons[0]), "MiNot connected");
  assert.equal(navButtons[0].props.disabled, false);
  navButtons[0].props.onClick();
  assert.deepEqual(pages, ["chat"]);

  const tree = renderSidebar({
    agent: null,
    status: null,
    rememberedAgentName: "Mi",
    serverConnection: { state: "disconnected", retry() {}, openSignIn() { signIns += 1; } },
    onPage: name => pages.push(name),
  });
  const nodes = elements(tree);
  const newTask = nodes.find(node => node.type === "Button");
  assert.equal(newTask.props["aria-label"], "New task");
  assert.equal(newTask.props.disabled, false);

  const attention = nodes.find(node => node.props?.className === "sidebar-attention");
  assert.equal(textOf(attention), "Not connected.Try again");

  // Routines tab disables New routine when no agent is connected.
  const routinesTree = renderSidebar({
    agent: null,
    status: null,
    sidebarMode: "routines",
    routinesLoaded: false,
    serverConnection: { state: "auth_required", retry() {}, openSignIn() { signIns += 1; } },
  });
  const routineNodes = elements(routinesTree);
  const newRoutine = routineNodes.find(node => node.type === "Button");
  assert.equal(newRoutine.props["aria-label"], "New routine");
  assert.equal(newRoutine.props.disabled, true);
  assert.ok(textOf(routinesTree).includes("Routines need Kadan to be connected."));
  const authAttention = routineNodes.find(node => node.props?.className === "sidebar-attention");
  assert.equal(textOf(authAttention), "Sign in to connect.Sign in");
  elements(authAttention).find(node => node.type === "button").props.onClick();
  assert.equal(signIns, 1);
});

const sampleRegularChats = [
  {
    id: "c-old",
    agent_key: "mi",
    conversation_scope: "regular_chat",
    title: "Older imported notes",
    external_source: "chatgpt",
    external_id: "gpt-1",
    memory_cursor: null,
    memory_cursor_seq: 0,
    message_count: 14,
    last_message_at: "2026-12-01T10:00:00Z",
    version: 2,
    created_at: "2026-12-01T09:00:00Z",
    updated_at: "2026-12-01T10:00:00Z",
  },
  {
    id: "c-new",
    agent_key: "mi",
    conversation_scope: "regular_chat",
    title: "Trip itinerary ideas",
    external_source: null,
    external_id: null,
    memory_cursor: null,
    memory_cursor_seq: 0,
    message_count: 4,
    last_message_at: "2026-12-07T18:30:00Z",
    version: 3,
    created_at: "2026-12-07T18:00:00Z",
    updated_at: "2026-12-07T18:30:00Z",
  },
];

test("Chats tab sits beside Tasks, searches chats, opens new/existing threads, and paginates with Show more chats", () => {
  const queries = [];
  const opened = [];
  let createdCount = 0;
  let loadedMore = 0;
  const tree = renderSidebar({
    sidebarMode: "chats",
    page: { name: "regular-chat", threadId: "c-new" },
    regularChats: sampleRegularChats,
    regularChatsLoaded: true,
    regularChatsHasMore: true,
    regularChatQuery: "",
    onRegularChatQueryChange: q => queries.push(q),
    onOpenRegularChat: id => opened.push(id),
    onNewRegularChat: () => { createdCount += 1; },
    onLoadMoreRegularChats: () => { loadedMore += 1; },
  });
  const nodes = elements(tree);
  const tabs = nodes.filter(n => n.props?.role === "tab");
  assert.deepEqual(tabs.map(textOf), ["Agents", "Chats", "Tasks", "Routines"]);
  assert.deepEqual(tabs.map(t => t.props["aria-selected"]), [false, true, false, false]);

  const searchInput = nodes.find(n => n.type === "input" && n.props?.type === "search");
  assert.equal(searchInput.props["aria-label"], "Search chats");
  assert.equal(searchInput.props.placeholder, "Search chats");
  searchInput.props.onChange({ target: { value: "itinerary" } });
  assert.deepEqual(queries, ["itinerary"]);

  const newChatBtn = nodes.find(n => n.type === "Button");
  assert.equal(newChatBtn.props["aria-label"], "New chat");
  assert.equal(newChatBtn.props.disabled, false);
  newChatBtn.props.onClick();
  assert.equal(createdCount, 1);

  const chatsSection = nodes.find(n => n.props?.["aria-label"] === "Chats");
  const rows = elements(chatsSection).filter(n => n.props?.className?.split?.(" ").includes("regular-chat-row"));
  assert.equal(rows.length, 2);
  // Sorted newest activity first: c-new before c-old.
  assert.ok(textOf(rows[0]).includes("Trip itinerary ideas"));
  assert.ok(rows[0].props.className.includes("selected"));
  assert.ok(textOf(rows[1]).includes("Older imported notes"));
  assert.ok(textOf(rows[1]).includes("ChatGPT"));

  elements(rows[1]).find(n => n.props?.className === "chat-row-open").props.onClick();
  assert.deepEqual(opened, ["c-old"]);

  const showMore = elements(chatsSection).find(n => n.props?.className === "work-show-more");
  assert.equal(textOf(showMore), "Show more chats");
  showMore.props.onClick();
  assert.equal(loadedMore, 1);
});

test("Chats tab shows plain loading, empty, search-empty, disconnected, and error states", () => {
  const loadingTree = renderSidebar({
    sidebarMode: "chats",
    regularChatsLoaded: false,
    regularChatsLoading: true,
  });
  assert.ok(textOf(loadingTree).includes("Loading chats…"));

  const emptyTree = renderSidebar({
    sidebarMode: "chats",
    regularChatsLoaded: true,
    regularChats: [],
    regularChatQuery: "",
  });
  assert.ok(textOf(emptyTree).includes("No chats yet"));

  const searchEmptyTree = renderSidebar({
    sidebarMode: "chats",
    regularChatsLoaded: true,
    regularChats: [],
    regularChatQuery: "missing topic",
  });
  assert.ok(textOf(searchEmptyTree).includes("No chats found"));

  const disconnectedTree = renderSidebar({
    sidebarMode: "chats",
    agent: null,
    regularChatsLoaded: false,
    serverConnection: { state: "disconnected", retry() {}, openSignIn() {} },
  });
  assert.ok(textOf(disconnectedTree).includes("Chats need Kadan to be connected."));
  const newBtn = elements(disconnectedTree).find(n => n.type === "Button");
  assert.equal(newBtn.props.disabled, true);

  const problem = Object.assign(new Error("offline"), { status: 0 });
  const retries = [];
  const errorTree = renderSidebar({
    sidebarMode: "chats",
    regularChatsLoaded: false,
    regularChatsLoading: false,
    regularChatsProblem: problem,
    onRetry: () => retries.push(true),
  });
  const chatsSection = elements(errorTree).find(n => n.props?.["aria-label"] === "Chats");
  const pm = elements(chatsSection).find(n => n.type === "ProblemMessage");
  assert.equal(pm.props.error, problem);
  pm.props.onRetry();
  assert.deepEqual(retries, [true]);
  assert.equal(textOf(chatsSection).includes("No chats yet"), false);
});

test("Chats row menu supports inline Rename and Delete confirmation dialog", async () => {
  const renamed = [];
  const deleted = [];
  // State slots: 0 query, 1 shelves, 2 settledLimit, 3 projects, 4 localMode, 5 routineShelves,
  // 6 renamingChatId, 7 renameChatDraft, 8 renameChatBusy, 9 renameChatError, 10 deletingChat
  const baseStates = ["", { working: true, snoozed: false, settled: false }, 25, [], "chats", { running: true, settled: false }];

  // Inline rename active for c-new
  const renameTree = renderSidebar(
    {
      sidebarMode: "chats",
      regularChats: sampleRegularChats,
      regularChatsLoaded: true,
      onRenameRegularChat: async (thread, title) => { renamed.push({ id: thread.id, title }); },
    },
    [...baseStates, "c-new", "Updated itinerary", false, "", null],
  );
  const renameForm = elements(renameTree).find(n => n.type === "form" && n.props?.className === "regular-chat-row-rename");
  assert.ok(renameForm);
  await renameForm.props.onSubmit({ preventDefault() {} });
  assert.deepEqual(renamed, [{ id: "c-new", title: "Updated itinerary" }]);

  // Delete confirmation dialog open for c-old
  const deleteTree = renderSidebar(
    {
      sidebarMode: "chats",
      regularChats: sampleRegularChats,
      regularChatsLoaded: true,
      onDeleteRegularChat: async (thread) => { deleted.push(thread.id); },
    },
    [...baseStates, null, "", false, "", sampleRegularChats[0]],
  );
  const dialog = elements(deleteTree).find(n => n.type === "ConfirmDialog");
  assert.ok(dialog);
  assert.equal(dialog.props.title, 'Delete "Older imported notes"?');
  assert.equal(dialog.props.confirm, "Delete");
  assert.equal(dialog.props.tone, "danger");
  await dialog.props.onConfirm();
  assert.deepEqual(deleted, ["c-old"]);
});
