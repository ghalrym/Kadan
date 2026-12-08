import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { afterEach, beforeEach, test } from "node:test";
import ts from "typescript";

const moduleUrl = (source) => `data:text/javascript,${encodeURIComponent(source)}`;
// Execute App's function and callbacks with state and child boundaries replaced.
// Effects are disabled: no mounted tree, browser, timers or service requests.
const reactUrl = moduleUrl(`
  export const state = [];
  let cursor = 0;
  export const begin = () => { cursor = 0; };
  export const useEffect = () => {};
  export const useCallback = callback => callback;
  export const useRef = current => ({ current });
  export function useState(initial) {
    const index = cursor++;
    if (!(index in state)) state[index] = typeof initial === 'function' ? initial() : initial;
    return [state[index], next => {
      state[index] = typeof next === 'function' ? next(state[index]) : next;
    }];
  }
`);
const jsxUrl = moduleUrl(`
  export const elements = [];
  export const jsx = (type, props, key) => {
    const element = { type, props, key };
    elements.push(element);
    return element;
  };
  export const jsxs = jsx;
  export const Fragment = 'Fragment';
`);
const appUrl = new URL("./App.tsx", import.meta.url).href;
const mocks = {
  react: reactUrl,
  "react/jsx-runtime": jsxUrl,
  "react-dom": moduleUrl("export const flushSync = callback => callback();"),
  "lucide-react": moduleUrl("export const Menu=''; export const PanelLeftOpen='';"),
  "./api": moduleUrl("export const agentPath = () => ''; export const setAgentApiTarget = () => {}; export const api = (...args) => { if (globalThis.__appApi) return globalThis.__appApi(...args); throw Error('Unexpected request'); }; export const allResources = api;"),
  "./networkAgents": moduleUrl("export const listNetworkAgents = async () => []; export const agentApiTargetForMachine = () => ({ kind: 'default' });"),
  "./NetworkAgentChat": moduleUrl("export default 'NetworkAgentChat';"),
  "./NetworkAgentSwitcher": moduleUrl("export default 'NetworkAgentSwitcher';"),
  "./desktop": moduleUrl("export const canManageConnections = () => false; export const getHostLogs = async () => []; export const isDesktopApp = () => false; export const getDesktopServerConfig = async () => ({ active_host: '', saved_servers: [] }); export const installDesktopUpdate = async () => ({ ok: true, target_version: null, restarting: false, message: '' });"),
  "./Pet.tsx": moduleUrl("export default 'Pet'; export const agentPet = () => null; export const useMood = () => [];"),
  "./GroupChat.tsx": moduleUrl("export default 'GroupChat';"),
  "./pet": moduleUrl("export const agentHue = () => 0;"),
  "./PetContext": moduleUrl("export const PetContext = { Provider: 'Provider' }; export const useAgentPet = () => null; export const usePetRefJob = () => null;"),
  "./community": moduleUrl("export const useProfile = () => ({ profile: { display_name: 'You', pet: null, version: 0 }, setProfile() {}, reload: async () => {} }); export const useGroupChatSummary = () => ({ summary: null, unread: false, onSnapshot() {} }); export const useChatUnread = () => false; export const useNavPreviews = () => ({ recentSpace: [], plugins: [] }); export const useDirectChats = () => ({ chats: [], loaded: true, unread: new Set(), onSnapshot() {} });"),
  "./profile": moduleUrl("export const saveProfile = async () => ({});"),
  "./work": moduleUrl("export const listWorkMachines = async () => []; export const listWorkThreads = async () => []; export const organizeWorkThread = async () => null; export const parseWorkHash = () => null;"),
  "./routines": moduleUrl("export const EMPTY_SETTLED_RUNS = { items: [], total: 0, hasMore: false, nextCursor: null, loadedExtraPages: false }; export const mergeSettledRunsRefresh = (prev, page) => ({ items: page.items, total: page.total, hasMore: page.has_more, nextCursor: page.next_cursor, loadedExtraPages: false }); export const appendSettledRunsPage = (prev, page) => ({ items: [...prev.items, ...page.items], total: page.total, hasMore: page.has_more, nextCursor: page.next_cursor, loadedExtraPages: true }); export const listRoutines = async () => ({ host_timezone: 'UTC', items: [] }); export const listRoutineRuns = async () => ({ items: [], total: 0, has_more: false, next_cursor: null, unread_failed_count: 0 }); export const getHeartbeatState = async () => ({ agent_key: 'agent', pulsing: false });"),
  "./regularChat": moduleUrl("export const EMPTY_REGULAR_CHATS = { items: [], total: 0, hasMore: false, nextCursor: null }; export const REGULAR_CHAT_PAGE_SIZE = 30; export const appendRegularChatsPage = (prev, page) => ({ items: [...prev.items, ...page.items], total: page.total, hasMore: page.has_more, nextCursor: page.next_cursor }); export const listRegularChats = async () => ({ items: [], total: 0, has_more: false, next_cursor: null }); export const renameRegularChat = async (_k, id, title) => ({ id, title, version: 2, created_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z', last_message_at: null }); export const deleteRegularChat = async () => {}; export const upsertRegularChat = (items, thread) => [thread, ...items.filter(item => item.id !== thread.id)]; export const removeRegularChat = (items, id) => items.filter(item => item.id !== id);"),
  ...Object.fromEntries(["Chat", "DirectChat", "PetEditor", "Plugins", "RegularChatView", "Sidebar", "SitesLibrary", "SpaceLibrary", "ConfirmDialog", "SettingsPage", "WorkThreadView", "NewRoutineView", "RoutineDetailView", "RoutineRunView", "ProfileDialog"].map(name => [`./${name}`, moduleUrl(`export default '${name}';`)])),
  "./agentSettings": moduleUrl("export const AgentSettingsContext = { Provider: 'AgentSettingsProvider' };"),
  "./ProblemMessage": moduleUrl("export default 'ProblemMessage'; export const ProblemDetails = 'ProblemDetails';"),
  "./ui": moduleUrl("export const Notice = 'Notice'; export const StatusPill = 'StatusPill'; export const EmptyState = 'EmptyState'; export const Loading = 'Loading'; export const Button = 'Button'; export const Choice = 'Choice';"),
  "./reloadOnReturn": moduleUrl("export const useReloadOnReturn = reload => { globalThis.__reloadOnReturn = reload; };"),
  "./serverConnection": moduleUrl("export const useServerConnection = () => ({ state: 'connected', detail: '', mode: null, activeHost: '', workLocalReady: false, dirtySyncPending: false, retry() {}, openSignIn() {} }); export const readRememberedAgentName = () => ''; export const rememberAgentName = () => {};"),
  "./ServerSettings": moduleUrl("export default 'ServerSettings'; export const runLocationLabel = (config) => config.mode === 'connect' ? config.active_host : 'This computer';"),
};
const loader = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL === appUrl) {
      const url = mocks[specifier] ?? (["./agentRuns", "./conversations", "./problem", "./settings/sections"].includes(specifier) ? new URL(`${specifier}.ts`, import.meta.url).href : null);
      if (url) return { url, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url !== appUrl) return nextLoad(url, context);
    const { outputText } = ts.transpileModule(readFileSync(new URL(url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
    });
    return { format: "module", source: outputText, shortCircuit: true };
  },
});
const { state, begin } = await import(reactUrl);
const { elements } = await import(jsxUrl);
const { default: App } = await import(appUrl);
loader.deregister();

const originals = new Map(["matchMedia", "document"].map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
// Slots follow App's useState calls; refs and effects do not consume these slots.
const AGENT = 0, SELECTION = 3,
  CHAIN = 4, PAGE = 5, STATUS = 6, ERROR = 7, LOADING = 10, BUSY = 11, RESOURCE_OWNER = 15;
// Added after every other useState in App.
const TASKS_LOADED = 34, TASKS_PROBLEM = 35;
const original = { id: "original", agent_key: "agent", title: "New chat", version: 3, messages: [] };
const replacement = { ...original, id: "replacement", version: 1 };
const select = (conversation) => {
  state[CHAIN] = conversation;
  state[SELECTION] = { owner: "agent", id: conversation.id };
};
beforeEach(() => {
  state.length = 0;
  state[AGENT] = { key: "agent", name: "Agent" };
  select(original);
  state[RESOURCE_OWNER] = "agent";
  Object.defineProperty(globalThis, "matchMedia", { configurable: true, value: () => ({ matches: false }) });
  Object.defineProperty(globalThis, "document", { configurable: true, value: {} });
});
afterEach(() => {
  delete globalThis.__appApi;
  delete globalThis.__reloadOnReturn;
  for (const [key, descriptor] of originals) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor);
    else delete globalThis[key];
  }
});
function render() {
  begin();
  elements.length = 0;
  App();
}
function find(type) {
  return elements.find(element => element.type === type);
}
function chat() {
  render();
  const result = find("Chat");
  assert.ok(result, "App must provide the selected chat");
  return result;
}

test("changing conversations remounts chat while new snapshots of the same conversation keep its identity", () => {
  const first = chat();
  state[CHAIN] = { ...original, version: 4 };
  assert.equal(chat().key, first.key);
  select(replacement);
  assert.notEqual(chat().key, first.key);
});

test("a previous chat callback cannot overwrite the newly selected conversation", () => {
  const previous = chat().props.onChange;
  select(replacement);
  chat();
  previous({ ...original, version: 10 });
  assert.equal(state[CHAIN], replacement);
});

test("the selected chat accepts newer messages and rejects late older snapshots", () => {
  const update = chat().props.onChange;
  const newer = { ...original, version: 4, messages: [{ id: "new-message" }] };
  update(newer);
  assert.equal(state[CHAIN], newer);
  update(original);
  assert.equal(state[CHAIN], newer);
});

test("renaming in Settings updates the agent's name without replacing the conversation", () => {
  state[AGENT] = { key: "agent", name: "Agent", selected_pet_id: "pet" };
  const previousChat = chat();
  find("AgentSettingsProvider").props.value.onAgentUpdated({ key: "agent", name: "Renamed" });
  assert.deepEqual(state[AGENT], { key: "agent", name: "Renamed", selected_pet_id: "pet" });
  assert.equal(state[CHAIN], original);
  const updatedChat = chat();
  assert.equal(updatedChat.key, previousChat.key);
  assert.equal(updatedChat.props.agentName, "Renamed");
});

test("agent self-rename callback updates the displayed agent name without remounting chat", () => {
  const first = chat();
  first.props.onAgentName("Mi");
  assert.equal(state[AGENT].name, "Mi");
  const updated = chat();
  assert.equal(updated.key, first.key);
  assert.equal(updated.props.agentName, "Mi");
});

test("plugins open while chat is busy and returning keeps the conversation", () => {
  state[BUSY] = true;
  const previous = chat();
  const sidebar = find("Sidebar");
  sidebar.props.onPage("plugins");
  render();
  assert.ok(find("Plugins"));
  assert.equal(find("Chat"), undefined);
  find("Sidebar").props.onPage("chat");
  assert.equal(chat().key, previous.key);
  assert.equal(state[CHAIN], original);
});

test("Space opens the library for the current agent and returning keeps the chat", () => {
  const previous = chat();
  find("Sidebar").props.onPage("space");
  render();
  assert.equal(find("SpaceLibrary").props.agentKey, "agent");
  assert.equal(find("Chat"), undefined);
  find("Sidebar").props.onPage("chat");
  assert.equal(chat().key, previous.key);
});

test("the chat agent card opens Settings at Your agent, or straight at its memories", () => {
  state[LOADING] = false;
  chat().props.onOpenSettings("your-agent");
  render();
  assert.deepEqual(state[PAGE], { name: "settings", section: "your-agent", linked: true });
  assert.equal(find("SettingsPage").props.section, "your-agent");
  assert.equal(find("AgentSettingsProvider").props.value.view, null);
  find("Sidebar").props.onPage("chat");
  render();
  chat().props.onOpenSettings("your-agent", "memories");
  render();
  const settings = () => find("AgentSettingsProvider").props.value;
  assert.equal(settings().view, "memories");
  settings().onViewShown();
  render();
  assert.equal(settings().view, null);
});

test("deleting the agent in Settings clears its chat and returns to chat", () => {
  state[LOADING] = false;
  chat();
  find("Sidebar").props.onOpenSettings("your-agent");
  render();
  find("AgentSettingsProvider").props.value.onAgentDeleted();
  assert.equal(state[AGENT], null);
  assert.equal(state[CHAIN], null);
  assert.deepEqual(state[PAGE], { name: "chat" });
});

test("the person's pet editor opens on its own from the profile, then the profile comes back", () => {
  render();
  find("Sidebar").props.onProfile();
  render();
  find("ProfileDialog").props.onEditPet();
  render();
  assert.equal(find("ProfileDialog"), undefined);
  const editor = elements.filter(element => element.type === "PetEditor").at(-1);
  assert.equal(editor.props.title, "Your pet");
  editor.props.onClose();
  render();
  assert.ok(find("ProfileDialog"));
  assert.equal(elements.some(element => element.type === "PetEditor" && element.props.title === "Your pet"), false);
});

test("Settings opens the person's pet editor without the profile dialog", () => {
  render();
  find("AgentSettingsProvider").props.value.onEditUserPet();
  render();
  const editor = elements.filter(element => element.type === "PetEditor").at(-1);
  assert.equal(editor.props.title, "Your pet");
  editor.props.onClose();
  render();
  assert.equal(find("ProfileDialog"), undefined);
});


const shownStatus = { tsuchi: { state: "ready" }, hikari: { state: "ready", model_id: null } };
function returnToKadan() {
  render();
  return globalThis.__reloadOnReturn();
}

test("coming back to Kadan reloads the agent, status, tasks and routines quietly", async () => {
  state[LOADING] = false;
  state[STATUS] = shownStatus;
  const fresh = { tsuchi: { state: "ready", message: "fresh" }, hikari: { state: "ready", model_id: null } };
  const requests = [];
  globalThis.__appApi = async (path) => {
    requests.push(path);
    if (path === "/agents") return [{ key: "agent", name: "Renamed elsewhere" }];
    if (path === "/status") return fresh;
    throw Error(`Unexpected request ${path}`);
  };
  const previous = chat();
  const page = state[PAGE];
  const pending = returnToKadan();
  assert.equal(state[LOADING], false, "no loading state while it reloads");
  assert.equal(state[ERROR], "");
  await pending;
  assert.deepEqual(requests.sort(), ["/agents", "/status"]);
  assert.equal(state[AGENT].name, "Renamed elsewhere");
  assert.equal(state[STATUS], fresh);
  assert.equal(state[LOADING], false);
  assert.equal(state[PAGE], page);
  assert.equal(state[CHAIN], original);
  assert.deepEqual(state[SELECTION], { owner: "agent", id: "original" });
  assert.equal(chat().key, previous.key);
});

test("a quiet reload that fails keeps everything on screen", async () => {
  state[LOADING] = false;
  state[STATUS] = shownStatus;
  globalThis.__appApi = async () => { throw Object.assign(Error("offline"), { status: 0 }); };
  const agent = state[AGENT];
  await returnToKadan();
  assert.equal(state[AGENT], agent);
  assert.equal(state[STATUS], shownStatus);
  assert.equal(state[ERROR], "");
  assert.equal(state[LOADING], false);
  assert.equal(state[CHAIN], original);
});

test("a quiet reload leaves a problem already on screen in place", async () => {
  state[LOADING] = false;
  state[STATUS] = shownStatus;
  const problem = Object.assign(Error("gone"), { status: 404 });
  state[ERROR] = problem;
  const requests = [];
  globalThis.__appApi = async (path) => {
    requests.push(path);
    if (path === "/status") return shownStatus;
    throw Object.assign(Error("busy"), { status: 503 });
  };
  await returnToKadan();
  assert.equal(state[ERROR], problem);
  assert.deepEqual(requests, ["/status"]);
});

test("the sidebar shows a failed first load of tasks as a problem until a load succeeds", async () => {
  state[LOADING] = false;
  state[STATUS] = shownStatus;
  const offline = Object.assign(Error("offline"), { status: 0 });
  globalThis.__appApi = async (path) => {
    if (path === "/agents") return [{ key: "agent", name: "Agent" }];
    return shownStatus;
  };
  render();
  assert.equal(find("Sidebar").props.tasksLoaded, false);
  state[TASKS_PROBLEM] = offline;
  render();
  assert.equal(find("Sidebar").props.tasksProblem, offline);
  await returnToKadan();
  assert.equal(state[TASKS_LOADED], true);
  assert.equal(state[TASKS_PROBLEM], "");
  render();
  assert.equal(find("Sidebar").props.tasksLoaded, true);
});
