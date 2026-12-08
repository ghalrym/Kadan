import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const source = ts.transpileModule(
  readFileSync(new URL("./YourAgentSection.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;
const settle = () => new Promise(resolve => setImmediate(resolve));

function open(overrides = {}) {
  const slots = [], effects = [], log = [];
  let cursor = 0, tree;
  const settings = {
    agent: { key: "mi", name: "Mi" },
    profile: { display_name: "Sam", pet: null, version: 1 },
    selectedPet: null,
    petScopeKey: "local:mi",
    view: null,
    onViewShown: () => log.push("view shown"),
    onAgentUpdated: agent => log.push(["agent", agent.name]),
    onAgentDeleted: () => log.push("deleted"),
    onProfileSaved: profile => log.push(["profile", profile.display_name]),
    onSelectAgentPet: async id => { log.push(["select pet", id]); },
    onRefreshAgentPet: async () => { log.push("refresh pet"); },
    onEditUserPet: () => log.push("user pet"),
    ...overrides,
  };
  const saves = [];
  const react = {
    useContext: () => settings,
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === "function" ? initial() : initial;
      return [slots[index], value => { slots[index] = typeof value === "function" ? value(slots[index]) : value; }];
    },
    useRef(initial) {
      const index = cursor++;
      return slots[index] ??= { current: initial };
    },
    useEffect(effect, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!dependencies || !previous || dependencies.some((value, i) => value !== previous.dependencies[i])) {
        const slot = slots[index] = { dependencies };
        effects.push(() => { slot.cleanup = effect(); });
      }
    },
  };
  // The section's own pieces are functions; render them in place so their hooks run too.
  const jsx = (type, props) => (typeof type === "function" ? type(props) : { type, props });
  const modules = {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "lucide-react": {},
    "../../server/AgentHistory": { default: "AgentHistory" },
    "../../server/AgentMemories": { default: "AgentMemories" },
    "../../server/AgentPage": { AgentBackup: "AgentBackup" },
    "../../server/AgentTrash": { default: "AgentTrash" },
    "../agentSettings": {
      AgentSettingsContext: {},
      async saveProfileRetrying(profile, change) { saves.push([profile.version, change]); return { ...profile, ...change }; },
    },
    "../ChatGptImportDialog": { default: "ChatGptImportDialog" },
    "../chatgptImport": {
      findActiveChatGptImportJob: overrides.findActiveChatGptImportJob ?? (async () => null),
      formatImportPhaseLabel: (job) => (job.status === "queued" ? "Queued…" : "Importing…"),
      isChatGptImportJobActive: (job) => job?.status === "queued" || job?.status === "running",
    },
    "../DeleteAgent": { default: "DeleteAgent" },
    "../PersonaEditor": { default: "PersonaEditor" },
    "../PetAvatar": { default: "PetAvatar", UserAvatar: "UserAvatar" },
    "../PetEditor": { default: "PetEditor" },
    "../PetContext": { useAgentPet: () => null, usePetRefSheet: () => null },
    "../ProblemMessage": { default: "ProblemMessage" },
    "../problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "../profile": { USER_SEED: "user" },
    "../RenameAgent": { default: "RenameAgent" },
    "../serverConnection": {
      useServerConnection: () => overrides.serverConnection ?? { state: "connected", retry() {}, openSignIn() {} },
    },
    "../ui": { Button: "Button", Loading: "Loading", Notice: "Notice", StatusPill: "StatusPill" },
  };
  const exports = {};
  runInNewContext(source, { exports, require: name => { assert.ok(name in modules, name); return modules[name]; } });
  const sectionStatus = overrides.status ?? { tsuchi: { state: "ready" }, hikari: { state: "ready", model_id: "inkling-2-mini-iq4-nl" } };
  const sectionProps = {
    status: sectionStatus,
    onOpenChats: overrides.onOpenChats,
    onOpenSpace: overrides.onOpenSpace,
    onOpenSites: overrides.onOpenSites,
  };
  function render() {
    cursor = 0;
    tree = exports.default(sectionProps);
    effects.splice(0).forEach(effect => effect());
  }
  function elements(node = tree) {
    if (!node || typeof node !== "object") return [];
    return [node, ...[node.props?.children].flat(Infinity).flatMap(child => elements(child ?? null))];
  }
  const text = node => [node?.props?.children].flat(Infinity).filter(part => typeof part === "string").join("");
  render();
  render();
  return {
    render, elements, log, saves, settings,
    find: predicate => elements().find(predicate),
    button: label => elements().find(node => (node.type === "button" || node.type === "Button") && elements(node).some(child => text(child).includes(label))),
    text,
  };
}

test("Your agent shows the name, pet, personality, saved things and Delete", () => {
  const view = open();
  assert.equal(view.find(node => node.type === "RenameAgent").props.agent.name, "Mi");
  assert.equal(view.find(node => node.type === "PersonaEditor").props.agentName, "Mi");
  const rows = view.elements().filter(node => node.type === "strong").map(view.text);
  assert.deepEqual(rows, ["Memories", "Chat history", "Trash", "Backup", "Import from ChatGPT", "Delete Mi"]);
  assert.equal(view.find(node => node.type === "AgentBackup").props.agent.key, "mi");
  assert.equal(view.find(node => node.type === "ChatGptImportDialog"), undefined);
  assert.deepEqual(view.elements().filter(node => node.type === "h2").map(view.text), ["Memories and data"]);
  assert.equal(view.find(node => node.type === "DeleteAgent"), undefined);
});

test("Your agent embeds the pet selector inline right after Personality without a popup button", async () => {
  const activePet = { id: "pet-1", prompt: "Copper fox", status: "ready" };
  const view = open({ selectedPet: activePet });
  const buttons = view.elements().filter(node => node.type === "Button" && /Change pet|Choose a pet/.test(view.text(node)));
  assert.equal(buttons.length, 0);

  const ordered = view.elements()
    .map(node => node.type)
    .filter(type => type === "PersonaEditor" || type === "PetEditor");
  assert.deepEqual(ordered, ["PersonaEditor", "PetEditor"]);

  const petEditor = view.find(node => node.type === "PetEditor");
  assert.equal(petEditor.props.inline, true);
  assert.equal(petEditor.props.agentKey, "mi");
  assert.equal(petEditor.props.agentName, "Mi");
  assert.equal(petEditor.props.selected, activePet);
  await petEditor.props.onSelect("pet-2");
  await petEditor.props.onRefreshSelection();
  assert.deepEqual(view.log, [["select pet", "pet-2"], "refresh pet"]);
});

test("Memories, Chat history and Trash open in the section with a way back", () => {
  const view = open();
  for (const [label, type] of [
    ["Memories", "AgentMemories"],
    ["Chat history", "AgentHistory"],
    ["Trash", "AgentTrash"],
  ]) {
    view.button(label).props.onClick();
    view.render();
    const target = view.find(node => node.type === type);
    assert.equal(target.props.agent?.key ?? target.props.agentKey, "mi");
    assert.equal(view.find(node => node.type === "h3").props.children, label);
    view.button("Your agent").props.onClick();
    view.render();
    assert.equal(view.find(node => node.type === type), undefined);
  }
});

test("See memories on the agent card opens memories straight away", () => {
  const view = open({ view: "memories" });
  assert.ok(view.find(node => node.type === "AgentMemories"));
  assert.deepEqual(view.log, ["view shown"]);
});

test("Import from ChatGPT opens the zip import dialog with agentKey and handoffs, and closes cleanly", () => {
  const handoffs = [];
  const view = open({
    onOpenChats: () => handoffs.push("chats"),
    onOpenSpace: () => handoffs.push("space"),
    onOpenSites: () => handoffs.push("sites"),
  });
  view.button("Import from ChatGPT").props.onClick();
  view.render();
  const dialog = view.find(node => node.type === "ChatGptImportDialog");
  assert.ok(dialog);
  assert.equal(dialog.props.agentKey, "mi");
  assert.equal(dialog.props.agentName, "Mi");
  dialog.props.onOpenChats();
  dialog.props.onOpenSpace();
  dialog.props.onOpenSites();
  assert.deepEqual(handoffs, ["chats", "space", "sites"]);
  dialog.props.onClose();
  view.render();
  assert.equal(view.find(node => node.type === "ChatGptImportDialog"), undefined);
});

test("Your agent detects a running ChatGPT import on open, shows View progress, and passes initialJob to resume", async () => {
  const runningJob = {
    id: "job-running-1",
    agent_key: "mi",
    status: "running",
    selected_categories: ["dot_chat", "regular_chat"],
    progress: { phase: "importing", message: "Importing Regular Chat…" },
  };
  const view = open({
    findActiveChatGptImportJob: async () => runningJob,
  });
  await settle();
  view.render();

  const pill = view.find(node => node.type === "StatusPill");
  assert.ok(pill);
  assert.equal(pill.props.tone, "busy");
  assert.equal(pill.props.children, "Importing…");

  const progressBtn = view.button("View progress");
  assert.ok(progressBtn);
  progressBtn.props.onClick();
  view.render();

  const dialog = view.find(node => node.type === "ChatGptImportDialog");
  assert.ok(dialog);
  assert.equal(dialog.props.initialJob, runningJob);
});

test("Delete asks for the agent's name in its own dialog and tells the app when it's done", () => {
  const view = open();
  view.button("Delete").props.onClick();
  view.render();
  const dialog = view.find(node => node.type === "DeleteAgent");
  assert.equal(dialog.props.agent.name, "Mi");
  dialog.props.onDeleted();
  assert.deepEqual(view.log, ["deleted"]);
  dialog.props.onClose();
  view.render();
  assert.equal(view.find(node => node.type === "DeleteAgent"), undefined);
});

test("Your agent shows a calm Not connected notice instead of spinning when disconnected", () => {
  const view = open({
    agent: null,
    serverConnection: { state: "disconnected", retry() {}, openSignIn() {} },
  });
  const notice = view.find(node => node.type === "Notice");
  assert.ok(notice);
  assert.match(view.text(notice), /isn't connected/);
  assert.equal(view.find(node => node.type === "Loading"), undefined);
});
