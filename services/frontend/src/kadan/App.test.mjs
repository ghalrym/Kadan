import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";
import * as problem from "./problem.ts";

const source = ts.transpileModule(
  readFileSync(new URL("./App.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;
const conversations = {};
runInNewContext(ts.transpileModule(
  readFileSync(new URL("./conversations.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } },
).outputText, { exports: conversations });
const agent = { key: "guide", name: "Guide" };
const persona = { id: "persona", agent_key: agent.key, kind: "persona", markdown: "Be precise." };
const chain = { id: "chain", agent_key: agent.key, kind: "conversation", title: "New chat", messages: [] };
const listed = [{ id: "chain", message_count: 1, updated_at: "2026-01-01T00:00:00Z" }];
const settle = () => new Promise(resolve => setImmediate(resolve));
// Renders the shared problem as an alert: its plain sentence and original text, then Try again.
function ProblemMessage({ error, about, onRetry }) {
  if (!problem.hasProblem(error)) return null;
  const { message, detail } = problem.describeProblem(error, about);
  return { type: "div", props: { role: "alert", children: [`${message} ${detail ?? ""}`.trim(),
    onRetry && { type: "button", props: { onClick: onRetry, children: "Try again" } }] } };
}
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

// Call App with in-memory hooks and service boundaries; no browser or mounted UI.
async function app(petResponses = [], agentResponses = [[agent]]) {
  const overrides = Array.isArray(petResponses) ? {} : petResponses;
  const slots = [], effects = [], requests = [];
  let cursor = 0, tree;
  const react = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === "function" ? initial() : initial;
      return [slots[index], value => {
        slots[index] = typeof value === "function" ? value(slots[index]) : value;
      }];
    },
    useRef(initial) {
      const index = cursor++;
      return slots[index] ??= { current: initial };
    },
    useCallback(callback, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!previous || dependencies.some((value, i) => value !== previous.dependencies[i])) {
        slots[index] = { dependencies, callback };
      }
      return slots[index].callback;
    },
    useEffect(effect, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!previous || dependencies.some((value, i) => value !== previous.dependencies[i])) {
        const slot = slots[index] = { dependencies };
        effects.push(() => { previous?.cleanup?.(); slot.cleanup = effect(); });
      }
    },
  };
  const jsx = (type, props) => type === ProblemMessage ? ProblemMessage(props) : { type, props };
  const modules = {
    react,
    "./problem": problem,
    "./ProblemMessage": { default: ProblemMessage, ProblemDetails: "ProblemDetails" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "react-dom": { flushSync: callback => callback() },
    "lucide-react": {},
    "./Chat": { default: "Chat" },
    "./CompanionRail": { default: "CompanionRail" },
    "./GroupChat.tsx": { default: "GroupChat" },
    "./DirectChat": { default: "DirectChat" },
    "./Plugins": { default: "Plugins" },
    "./RegularChatView": { default: "RegularChatView" },
    "./regularChat": {
      EMPTY_REGULAR_CHATS: { items: [], total: 0, hasMore: false, nextCursor: null },
      REGULAR_CHAT_PAGE_SIZE: 30,
      appendRegularChatsPage: (prev, page) => ({
        items: [...prev.items, ...page.items],
        total: page.total,
        hasMore: page.has_more,
        nextCursor: page.next_cursor,
      }),
      listRegularChats: async (_key, opts = {}) => {
        requests.push({ regularChats: "list", ...opts });
        return overrides.regularChatsPage ?? { items: [], total: 0, has_more: false, next_cursor: null };
      },
      renameRegularChat: async (_key, id, title) => {
        requests.push({ regularChats: "rename", id, title });
        return { id, title, version: 2, updated_at: "2026-12-07T00:00:00Z", created_at: "2026-12-07T00:00:00Z", last_message_at: null };
      },
      deleteRegularChat: async (_key, id) => {
        requests.push({ regularChats: "delete", id });
      },
      upsertRegularChat: (items, thread) => [thread, ...items.filter(item => item.id !== thread.id)],
      removeRegularChat: (items, id) => items.filter(item => item.id !== id),
    },
    "./Sidebar": { default: "Sidebar" },
    "./SitesLibrary": { default: "SitesLibrary" },
    "./SpaceLibrary": { default: "SpaceLibrary" },
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./ServerSettings": { default: "ServerSettings", runLocationLabel: (config) => config.mode === "connect" ? config.active_host : "This computer" },
    "./SettingsPage": { default: "SettingsPage" },
    "./NetworkAgentChat": { default: "NetworkAgentChat" },
    "./NetworkAgentSwitcher": { default: "NetworkAgentSwitcher" },
    "./networkAgents": {
      listNetworkAgents: async () => [],
      agentApiTargetForMachine: () => ({ kind: "default" }),
    },
    "./reloadOnReturn": { useReloadOnReturn: () => {} },
    "./serverConnection": {
      useServerConnection: () => overrides.serverConnection ?? {
        state: "connected",
        detail: "",
        mode: null,
        activeHost: "",
        workLocalReady: false,
        dirtySyncPending: false,
        retry() {},
        openSignIn() {},
      },
      readRememberedAgentName: () => overrides.rememberedAgentName ?? "",
      rememberAgentName: () => {},
    },
    "./settings/sections": { parseSettingsHash: () => null },
    "./WorkThreadView": { default: "WorkThreadView" },
    "./NewRoutineView": { default: "NewRoutineView" },
    "./RoutineDetailView": { default: "RoutineDetailView" },
    "./RoutineRunView": { default: "RoutineRunView" },
    "./work": {
      listWorkMachines: async () => [],
      listWorkThreads: async () => [],
      organizeWorkThread: async () => null,
      parseWorkHash: () => null,
    },
    "./routines": {
      EMPTY_SETTLED_RUNS: { items: [], total: 0, hasMore: false, nextCursor: null, loadedExtraPages: false },
      mergeSettledRunsRefresh: (_prev, page) => ({
        items: page.items,
        total: page.total,
        hasMore: page.has_more,
        nextCursor: page.next_cursor,
        loadedExtraPages: false,
      }),
      appendSettledRunsPage: (prev, page) => ({
        items: [...prev.items, ...page.items],
        total: page.total,
        hasMore: page.has_more,
        nextCursor: page.next_cursor,
        loadedExtraPages: true,
      }),
      listRoutines: async () => {
        requests.push({ routines: "list" });
        return { host_timezone: "UTC", items: [] };
      },
      listRoutineRuns: async () => ({ items: [], total: 0, has_more: false, next_cursor: null, unread_failed_count: 0 }),
      getHeartbeatState: async () => ({ agent_key: agent.key, pulsing: false }),
    },
    "./desktop": {
      getHostLogs: async () => [],
      isDesktopApp: () => false,
      getDesktopServerConfig: async () => ({ active_host: "http://127.0.0.1:8000", saved_servers: [] }),
    },
    "./conversations": conversations,
    "./agentRuns": { latestConversation: (current, incoming) => current.id === incoming.id && incoming.version > current.version ? incoming : current },
    "./Hatch": { default: "Hatch" },
    "./Pet.tsx": { agentPet: () => ({ url: "hatchling" }) },
    "./pet": { agentHue: () => 252 },
    "./PetEditor": { default: "PetEditor" },
    "./agentSettings": { AgentSettingsContext: { Provider: "AgentSettingsProvider" } },
    "./PetContext": { PetContext: { Provider: "PetProvider" }, usePetRefJob: () => null },
    "./ProfileDialog": { default: "ProfileDialog" },
    "./community": {
      useProfile: () => ({ profile: { display_name: "You", pet: null, version: 0 }, setProfile() {}, reload: async () => {} }),
      useGroupChatSummary: () => ({ summary: null, unread: false, onSnapshot() {} }),
      useChatUnread: () => false,
      useNavPreviews: () => ({ recentSpace: [], plugins: [] }),
      useDirectChats: () => ({ chats: [], loaded: true, unread: new Set(), onSnapshot() {} }),
    },
    "./profile": { saveProfile: async () => ({}) },
    "./api": {
      agentPath: key => `/agents/${key}`,
      setAgentApiTarget: () => {},
      async allResources(key, kind) {
        requests.push({ key, kind });
        return overrides.allResources ? overrides.allResources(key, kind) : [persona];
      },
      async api(path, body, method) {
        // Every agent lists the one chat below unless a test says otherwise.
        if (path.endsWith("/conversations") && !body) return listed;
        if (overrides.api) return overrides.api(path, body, method);
        if (path === "/agents") return agentResponses.shift() ?? [agent];
        if (path.includes("/resources/")) return chain;
        if (path.endsWith("/pet")) {
          requests.push({ path, body, method });
          const response = petResponses.shift();
          if (response instanceof Error) throw response;
          return response ?? null;
        }
        if (path === "/status") return null;
        assert.fail(`Unexpected API call: ${path}`);
      },
    },
  };
  const exports = {};
  runInNewContext(source, {
    exports,
    require: name => { assert.ok(name in modules, name); return modules[name]; },
    document: {},
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
    setInterval: () => 0,
    clearInterval() {},
    setTimeout: () => 0,
    clearTimeout() {},
  });
  function render() {
    cursor = 0;
    tree = exports.default();
    effects.splice(0).forEach(effect => effect());
  }
  function findAll(predicate, node = tree) {
    if (!node || typeof node !== "object") return [];
    return [
      ...(predicate(node) ? [node] : []),
      ...[node.props?.children].flat(Infinity).flatMap(child => findAll(predicate, child ?? null)),
    ];
  }
  // Agent, then chats and Spaces, then the open chat each load in a later render.
  for (let i = 0; i < 5; i++) {
    render();
    await new Promise(resolve => setImmediate(resolve));
  }
  return { render, findAll, requests };
}

test("the sidebar moves between chat and Plugins", async () => {
  const view = await app();
  const sidebar = () => view.findAll(node => node.type === "Sidebar")[0];
  const count = type => view.findAll(node => node.type === type).length;
  assert.equal(sidebar().props.page.name, "chat");
  assert.equal(count("Chat"), 1);
  sidebar().props.onPage("plugins");
  view.render();
  assert.equal(count("Plugins"), 1);
  assert.equal(count("Chat"), 0);
  sidebar().props.onPage("chat");
  view.render();
  assert.equal(count("Chat"), 1);
  assert.equal(count("Plugins"), 0);
});

test("Sites opens for the active agent and Ask agent to edit returns to chat with a pre-filled draft", async () => {
  const view = await app();
  const sidebar = () => view.findAll(node => node.type === "Sidebar")[0];
  sidebar().props.onPage("sites");
  view.render();
  const sites = view.findAll(node => node.type === "SitesLibrary")[0];
  assert.ok(sites);
  assert.equal(sites.props.agentKey, agent.key);
  assert.equal(sites.props.agentName, agent.name);

  sites.props.onAskAgentToEdit('Please update my "Habits" site (/sites/habits/): ');
  view.render();
  const chat = view.findAll(node => node.type === "Chat")[0];
  assert.ok(chat);
  assert.equal(chat.props.draftRequest.text, 'Please update my "Habits" site (/sites/habits/): ');

  chat.props.onDraftRequestConsumed();
  view.render();
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.draftRequest, null);
});

test("chat hands the agent and the way to Settings › Your agent without listing a persona library", async () => {
  const view = await app();
  assert.deepEqual(view.requests.filter(request => request.kind), []);
  const chat = view.findAll(node => node.type === "Chat")[0];
  assert.equal(chat.props.agentKey, agent.key);
  assert.equal(chat.props.chain, chain);
  assert.equal(view.findAll(node => node.type === "AgentSettingsProvider")[0].props.value.agent.key, agent.key);
  chat.props.onOpenSettings("your-agent");
  view.render();
  const settings = view.findAll(node => node.type === "SettingsPage")[0];
  assert.equal(settings.props.section, "your-agent");
});

test("chat's fix buttons open the exact Settings section, and Open after saving opens that page in Space", async () => {
  const view = await app();
  view.findAll(node => node.type === "Chat")[0].props.onOpenSettings("ai-models");
  view.render();
  const settings = view.findAll(node => node.type === "SettingsPage")[0];
  assert.equal(settings.props.section, "ai-models");
  assert.equal(settings.props.linked, true);
  view.findAll(node => node.type === "Sidebar")[0].props.onPage("chat");
  view.render();
  view.findAll(node => node.type === "Chat")[0].props.onOpenSpace("page-1");
  view.render();
  assert.equal(view.findAll(node => node.type === "SpaceLibrary")[0].props.openId, "page-1");
});

test("retry reloads the selected pet after a failed effect and clears its error on success", async () => {
  const selected = { id: "fox", version: 1 };
  const view = await app([new Error("Storage unavailable"), selected]);
  const banner = () => view.findAll(node => node.props?.role === "alert")[0];
  assert.match(banner().props.children[0], /Storage unavailable/);
  assert.equal(view.requests.filter(request => request.path?.endsWith("/pet")).length, 1);
  view.findAll(node => node.type === "button", banner())[0].props.onClick();
  view.render();
  await new Promise(resolve => setImmediate(resolve));
  view.render();
  assert.equal(view.requests.filter(request => request.path?.endsWith("/pet")).length, 2);
  assert.equal(banner(), undefined);
  assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.guide, selected);
});

test("a failed pet retry stays visible and can be retried again", async () => {
  const view = await app([new Error("First failure"), new Error("Still unavailable"), null]);
  const banner = () => view.findAll(node => node.props?.role === "alert")[0];
  for (const message of [/First failure/, /Still unavailable/]) {
    assert.match(banner().props.children[0], message);
    view.findAll(node => node.type === "button", banner())[0].props.onClick();
    view.render();
    await new Promise(resolve => setImmediate(resolve));
    view.render();
  }
  assert.equal(banner(), undefined);
  assert.equal(view.requests.filter(request => request.path?.endsWith("/pet")).length, 3);
});

function openPetEditor(view) {
  view.findAll(node => node.type === "Chat")[0].props.onEditPet();
  view.render();
  return view.findAll(node => node.type === "PetEditor")[0];
}

test("a successful editor refresh clears an initial selected-pet load error", async () => {
  const selected = { id: "fox", version: 1 };
  const view = await app([new Error("Storage unavailable"), selected]);
  assert.match(view.findAll(node => node.props?.role === "alert")[0].props.children[0], /Storage unavailable/);
  await openPetEditor(view).props.onRefreshSelection();
  view.render();
  assert.equal(view.findAll(node => node.props?.role === "alert").length, 0);
  assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.guide, selected);
});

test("an older effect failure cannot restore the error after an editor refresh succeeds", async () => {
  const initial = deferred();
  const selected = { id: "fox", version: 1 };
  const view = await app([initial.promise, selected]);
  await openPetEditor(view).props.onRefreshSelection();
  view.render();
  initial.reject(new Error("Old request failed"));
  await settle();
  view.render();
  assert.equal(view.findAll(node => node.props?.role === "alert").length, 0);
  assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.guide, selected);
});

for (const reconciled of [false, true]) {
  test(`${reconciled ? "reconciled" : "successful"} pet selection clears an initial load error`, async () => {
    const selected = { id: "fox", version: 1 };
    const responses = [new Error("Storage unavailable"), ...(reconciled ? [new Error("Response lost"), selected] : [selected])];
    const view = await app(responses);
    assert.equal(view.findAll(node => node.props?.role === "alert").length, 1);
    await openPetEditor(view).props.onSelect("fox");
    view.render();
    assert.equal(view.findAll(node => node.props?.role === "alert").length, 0);
    assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.guide, selected);
  });
}

async function switchAgent(view) {
  view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  await settle();
  view.render();
  await settle();
  view.render();
}

for (const next of [[], [{ key: "other", name: "Other" }]]) {
  test(`switching to ${next.length ? "another agent" : "no agent"} clears the previous pet error`, async () => {
    const view = await app([new Error("Old error"), null], [[agent], next]);
    assert.equal(view.findAll(node => node.props?.role === "alert").length, 1);
    await switchAgent(view);
    assert.equal(view.findAll(node => node.props?.role === "alert").length, 0);
  });
}

test("a delayed selection from the old agent cannot block or replace the new agent's pet", async () => {
  const delayed = deferred();
  const selected = { id: "otter", version: 1 };
  const view = await app([null, delayed.promise, selected], [[agent], [{ key: "other", name: "Other" }]]);
  const pending = openPetEditor(view).props.onSelect("fox");
  await switchAgent(view);
  assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.other, selected);
  delayed.resolve({ id: "fox", version: 1 });
  await pending;
  view.render();
  assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.other, selected);
});

test("a delayed failed read from an old agent cannot restore its error after a switch", async () => {
  const delayed = deferred();
  const view = await app([delayed.promise, null], [[agent], [{ key: "other", name: "Other" }]]);
  await switchAgent(view);
  delayed.reject(new Error("Old error"));
  await settle();
  view.render();
  assert.equal(view.findAll(node => node.props?.role === "alert").length, 0);
});

test("a delayed selection remains stale after switching away and back to the same agent", async () => {
  const delayed = deferred();
  const current = { id: "new-fox", version: 2 };
  const view = await app([null, delayed.promise, null, current], [[agent], [{ key: "other", name: "Other" }], [agent]]);
  const pending = openPetEditor(view).props.onSelect("old-fox");
  await switchAgent(view);
  await switchAgent(view);
  assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.guide, current);
  delayed.resolve({ id: "old-fox", version: 1 });
  await pending;
  view.render();
  assert.equal(view.findAll(node => node.type === "PetProvider")[0].props.value.guide, current);
});

const tick = () => new Promise(resolve => setImmediate(resolve));

test("a new agent never receives the old agent's resources when its load fails", async () => {
  const other = { key: "other", name: "Other" };
  let selected = agent;
  const view = await app({
    api: async path => {
      if (path === "/agents") return [selected];
      if (path === "/status" || path.endsWith("/pet")) return null;
      if (path === "/agents/guide/resources/chain") return chain;
      if (path === "/agents/other/resources/chain") throw Error("conversation unavailable");
      assert.fail(path);
    },
    allResources: async key => key === "guide" ? [persona] : [],
  });
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.chain, chain);
  selected = other;
  view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  await tick();
  view.render();
  assert.equal(view.findAll(node => node.type === "Chat").length, 0);
  await tick();
  view.render();
  await tick();
  view.render();
  assert.equal(view.findAll(node => node.type === "Chat").length, 0);
  assert.match(view.findAll(node => node.props?.role === "alert")[0].props.children[0], /conversation unavailable/);
});

test("late resource responses from a previous refresh cannot replace the latest resources", async () => {
  const delayed = deferred();
  let calls = 0;
  const newest = { ...chain, version: 3 };
  const view = await app({
    api: async path => {
      if (path === "/agents") return [agent];
      if (path === "/status" || path.endsWith("/pet")) return null;
      if (path.includes("/resources/")) return ++calls === 1 ? { ...chain, version: 1 } : calls === 2 ? delayed.promise : newest;
      assert.fail(path);
    },
  });
  const refresh = () => view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  refresh(); await tick(); view.render();
  refresh(); await tick(); view.render(); await tick(); view.render();
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.chain, newest);
  delayed.resolve({ ...chain, version: 5 });
  await tick(); view.render();
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.chain, newest);
});

test("a late pet selection from another agent cannot replace the current pet", async () => {
  const delayed = deferred();
  const other = { key: "other", name: "Other" };
  const otherPet = { id: "other-pet", version: 1 };
  let selected = agent;
  const view = await app({
    api: async path => {
      if (path === "/agents") return [selected];
      if (path === "/status") return null;
      if (path === "/agents/guide/pet") return delayed.promise;
      if (path === "/agents/other/pet") return otherPet;
      if (path.includes("/resources/")) return { ...chain, agent_key: selected.key };
      assert.fail(path);
    },
  });
  selected = other;
  view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  await tick(); view.render(); await tick(); view.render();
  delayed.resolve({ id: "old-pet", version: 1 });
  await tick(); view.render();
  const pets = view.findAll(node => node.type === "PetProvider")[0].props.value;
  assert.equal(pets.other, otherPet);
  assert.equal(pets.guide, undefined);
});

test("the newest agent refresh wins when an earlier agent request finishes late", async () => {
  const delayed = deferred();
  const other = { key: "other", name: "Other" };
  let calls = 0;
  const view = await app({
    api: async path => {
      if (path === "/agents") return ++calls === 1 ? [agent] : calls === 2 ? delayed.promise : [other];
      if (path === "/status" || path.endsWith("/pet")) return null;
      if (path.includes("/resources/")) return { ...chain, agent_key: path.split("/")[2] };
      assert.fail(path);
    },
    allResources: async key => [{ ...persona, agent_key: key }],
  });
  const refresh = () => view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  refresh(); refresh(); await tick(); view.render(); await tick(); view.render(); await tick(); view.render();
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.agentKey, "other");
  delayed.resolve([agent]); await tick(); view.render();
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.agentKey, "other");
});

test("a failed refresh for the same agent retains its last loaded conversation", async () => {
  let fail = false;
  const view = await app({
    api: async path => {
      if (path === "/agents") return [agent];
      if (path === "/status" || path.endsWith("/pet")) return null;
      if (path.includes("/resources/")) {
        if (fail) throw Error("unavailable");
        return chain;
      }
      assert.fail(path);
    },
  });
  fail = true;
  view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  await tick(); view.render(); await tick(); view.render();
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.chain, chain);
  assert.match(view.findAll(node => node.props?.role === "alert")[0].props.children[0], /unavailable/);
});

test("a delayed refresh cannot replace newer messages received during that refresh", async () => {
  const delayed = deferred();
  const initial = { ...chain, version: 1 };
  const newer = { ...chain, version: 3 };
  let calls = 0;
  const view = await app({
    api: async path => {
      if (path === "/agents") return [agent];
      if (path === "/status" || path.endsWith("/pet")) return null;
      if (path.includes("/resources/")) return ++calls === 1 ? initial : delayed.promise;
      assert.fail(path);
    },
  });
  view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  await tick(); view.render();
  view.findAll(node => node.type === "Chat")[0].props.onChange(newer);
  delayed.resolve({ ...chain, version: 2 });
  await tick(); view.render();
  assert.equal(view.findAll(node => node.type === "Chat")[0].props.chain, newer);
});

test("a previous agent's chat callback cannot update the newly loaded agent", async () => {
  const other = { key: "other", name: "Other" };
  const otherChain = { ...chain, agent_key: "other", version: 1 };
  const otherPersona = { ...persona, agent_key: "other" };
  let selected = agent;
  const view = await app({
    api: async path => {
      if (path === "/agents") return [selected];
      if (path === "/status" || path.endsWith("/pet")) return null;
      if (path.includes("/resources/")) return selected.key === "other" ? otherChain : { ...chain, version: 1 };
      assert.fail(path);
    },
    allResources: async key => key === "other" ? [otherPersona] : [persona],
  });
  const previous = view.findAll(node => node.type === "Chat")[0].props.onChange;
  selected = other;
  view.findAll(node => node.type === "Sidebar")[0].props.onRetry();
  await tick(); view.render(); await tick(); view.render(); await tick(); view.render();
  previous({ ...chain, version: 10 });
  view.render();
  const chat = view.findAll(node => node.type === "Chat")[0];
  assert.equal(chat.props.agentKey, "other");
  assert.equal(chat.props.chain, otherChain);
});

test("switching the sidebar to Routines triggers one refresh without duplicating the effect fetch", async () => {
  const view = await app();
  const before = view.requests.filter(r => r.routines === "list").length;
  const sidebar = view.findAll(node => node.type === "Sidebar")[0];
  sidebar.props.onSidebarModeChange("routines");
  view.render();
  await settle();
  const after = view.requests.filter(r => r.routines === "list").length;
  assert.equal(after - before, 1);
});

test("the startup screen says Kadan can't be reached in plain words with one Try again", async () => {
  const view = await app({ api(path) {
    if (path === "/agents") throw new TypeError("Failed to fetch");
    return null;
  } });
  const heading = view.findAll(node => node.type === "h2")[0];
  assert.equal(heading.props.children, "Can't connect to Kadan.");
  const buttons = view.findAll(node => node.type === "button" && node.props.className === "primary");
  assert.deepEqual(buttons.map(node => node.props.children), ["Try again"]);
  assert.equal(view.findAll(node => node.type === "ProblemDetails")[0].props.detail, "Failed to fetch");
  assert.equal(view.findAll(node => node.props?.role === "alert").length, 0);
});

test("launching disconnected opens Tasks directly, keeps Settings working, and shows Not connected for agent views", async () => {
  const calls = [];
  const view = await app({
    serverConnection: {
      state: "disconnected",
      detail: "connection refused",
      mode: "connect",
      activeHost: "http://gpu-box:8000",
      workLocalReady: true,
      dirtySyncPending: false,
      retry() { calls.push("retry"); },
      openSignIn() { calls.push("signin"); },
    },
    rememberedAgentName: "Mi",
    api(path) {
      calls.push(path);
      return null;
    },
  });
  // Initial page is work-new and server endpoints were not called while disconnected.
  assert.equal(view.findAll(node => node.type === "WorkThreadView").length, 1);
  assert.equal(calls.filter(c => c === "/agents" || c === "/status").length, 0);
  const sidebar = () => view.findAll(node => node.type === "Sidebar")[0];
  assert.equal(sidebar().props.rememberedAgentName, "Mi");
  assert.equal(sidebar().props.serverConnection.state, "disconnected");

  // Settings opens normally without an agent.
  sidebar().props.onPage("settings");
  view.render();
  assert.equal(view.findAll(node => node.type === "SettingsPage").length, 1);

  // Opening Chat shows Not connected with Open Tasks and Try again.
  sidebar().props.onPage("chat");
  view.render();
  assert.equal(view.findAll(node => node.type === "h2")[0].props.children, "Not connected");
  const openTasks = view.findAll(node => node.type === "button" && node.props.children === "Open Tasks")[0];
  assert.ok(openTasks);
  openTasks.props.onClick();
  view.render();
  assert.equal(view.findAll(node => node.type === "WorkThreadView").length, 1);
});

test("reconnecting while in a task loads the agent without kicking the user back to chat", async () => {
  let connState = "disconnected";
  const serverConnection = {
    get state() { return connState; },
    detail: "",
    mode: "connect",
    activeHost: "http://gpu-box:8000",
    workLocalReady: true,
    dirtySyncPending: false,
    retry() {},
    openSignIn() {},
  };
  const view = await app({
    serverConnection,
    api: async path => {
      if (path === "/agents") return [agent];
      if (path === "/status" || path.endsWith("/pet")) return null;
      if (path.includes("/resources/")) return chain;
      assert.fail(path);
    },
  });
  view.findAll(node => node.type === "Sidebar")[0].props.onOpenWorkThread("thr-local-1");
  view.render();
  assert.equal(view.findAll(node => node.type === "WorkThreadView")[0].props.threadId, "thr-local-1");

  connState = "connected";
  for (let i = 0; i < 4; i++) {
    view.render();
    await settle();
  }
  assert.equal(view.findAll(node => node.type === "Sidebar")[0].props.agent.key, "guide");
  assert.equal(view.findAll(node => node.type === "WorkThreadView")[0].props.threadId, "thr-local-1");
});

test("switching to Chats loads Regular Chats, opens RegularChat view, and promotes brand-new thread without remounting", async () => {
  const existingThread = {
    id: "rc-1",
    agent_key: "guide",
    conversation_scope: "regular_chat",
    title: "Saved topic",
    external_source: null,
    external_id: null,
    memory_cursor: null,
    memory_cursor_seq: 0,
    message_count: 2,
    last_message_at: "2026-12-07T12:00:00Z",
    version: 1,
    created_at: "2026-12-07T11:00:00Z",
    updated_at: "2026-12-07T12:00:00Z",
  };
  const view = await app({
    regularChatsPage: { items: [existingThread], total: 1, has_more: false, next_cursor: null },
  });
  const sidebar = () => view.findAll(node => node.type === "Sidebar")[0];
  sidebar().props.onSidebarModeChange("chats");
  view.render();
  await settle();
  view.render();

  assert.equal(view.requests.some(r => r.regularChats === "list"), true);
  assert.deepEqual(sidebar().props.regularChats.map(c => c.id), ["rc-1"]);

  // Clicking New chat opens RegularChatView with threadId = null.
  sidebar().props.onNewRegularChat();
  view.render();
  const initialRegularChat = view.findAll(node => node.type === "RegularChatView")[0];
  assert.ok(initialRegularChat);
  assert.equal(initialRegularChat.props.threadId, null);

  // Promoting the brand-new thread updates threadId and sidebar list cleanly.
  const createdThread = { ...existingThread, id: "rc-2", title: "Fresh chat" };
  initialRegularChat.props.onThreadCreated(createdThread);
  view.render();
  const promoted = view.findAll(node => node.type === "RegularChatView")[0];
  assert.equal(promoted.props.threadId, "rc-2");
  assert.deepEqual(sidebar().props.regularChats.map(c => c.id), ["rc-2", "rc-1"]);

  // Deleting the open thread removes it and resets to a fresh brand-new chat.
  await sidebar().props.onDeleteRegularChat(createdThread);
  view.render();
  assert.deepEqual(sidebar().props.regularChats.map(c => c.id), ["rc-1"]);
  assert.equal(view.findAll(node => node.type === "RegularChatView")[0].props.threadId, null);
});

test("Settings destination handoffs open Chats, Space, and Sites directly in Kadan", async () => {
  const importedThread = {
    id: "rc-imported-1",
    agent_key: "guide",
    conversation_scope: "regular_chat",
    title: "Imported ChatGPT thread",
    external_source: "chatgpt",
    external_id: "conv-1",
    memory_cursor: null,
    memory_cursor_seq: 0,
    message_count: 6,
    last_message_at: "2026-12-07T12:00:00Z",
    version: 1,
    created_at: "2026-12-07T11:00:00Z",
    updated_at: "2026-12-07T12:00:00Z",
  };
  const view = await app({
    regularChatsPage: { items: [importedThread], total: 1, has_more: false, next_cursor: null },
  });
  const sidebar = () => view.findAll(node => node.type === "Sidebar")[0];

  // Open Settings › Your agent and trigger Open Chats.
  sidebar().props.onOpenSettings("your-agent");
  view.render();
  const settingsForChats = view.findAll(node => node.type === "SettingsPage")[0];
  assert.ok(settingsForChats);
  settingsForChats.props.onOpenChats();
  view.render();
  await settle();
  view.render();
  assert.equal(sidebar().props.sidebarMode, "chats");
  assert.equal(view.findAll(node => node.type === "RegularChatView").length, 1);
  assert.deepEqual(sidebar().props.regularChats.map(c => c.id), ["rc-imported-1"]);

  // Return to Settings and trigger Open Space.
  sidebar().props.onOpenSettings("your-agent");
  view.render();
  view.findAll(node => node.type === "SettingsPage")[0].props.onOpenSpace();
  view.render();
  assert.equal(view.findAll(node => node.type === "SpaceLibrary").length, 1);

  // Return to Settings and trigger Open Sites.
  sidebar().props.onOpenSettings("your-agent");
  view.render();
  view.findAll(node => node.type === "SettingsPage")[0].props.onOpenSites();
  view.render();
  assert.equal(view.findAll(node => node.type === "SitesLibrary").length, 1);
});
