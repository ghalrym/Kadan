import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";
import * as chatActions from "./chatActions.ts";
import * as agentRuns from "./agentRuns.ts";
import * as outbox from "./outbox.ts";
import * as problem from "./problem.ts";

const componentSource = ts.transpileModule(readFileSync(new URL("./ChatMenu.tsx", import.meta.url), "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
}).outputText;
const { conversationMarkdown, chatFileName } = await import("./chatExport.ts");
const state = [];
const updates = [];
function loadMenu() {
  const exports = {};
  const jsx = (type, props) => ({ type, props });
  runInNewContext(componentSource, {
    exports, Blob, URL, setTimeout: (...args) => globalThis.setTimeout(...args),
    window: globalThis.window, document: globalThis.document,
    require: name => ({
      react: { useState: value => [value, next => updates.push(next)] },
      "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
      "react/jsx-runtime": { jsx, jsxs: jsx },
      "./ActionMenu": { default: "ActionMenu" },
      "./ProblemMessage": { default: "ProblemMessage" },
      "./chatActions": chatActions,
      "./chatExport": { conversationMarkdown, chatFileName },
      "./problem": problem,
    })[name],
  });
  return exports.default;
}

const originals = new Map(["window", "document", "setTimeout"].map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
const createUrl = URL.createObjectURL;
const revokeUrl = URL.revokeObjectURL;
let blob, link, release;
beforeEach(() => {
  state.length = 0;
  updates.length = 0;
  link = { click: () => state.push("click"), remove: () => state.push("remove") };
  Object.defineProperty(globalThis, "window", { configurable: true, value: { location: { origin: "https://kadan.example" } } });
  Object.defineProperty(globalThis, "document", { configurable: true, value: {
    createElement: type => { assert.equal(type, "a"); return link; },
    body: { appendChild: element => { assert.equal(element, link); state.push("append"); } },
  } });
  Object.defineProperty(globalThis, "setTimeout", { configurable: true, value: callback => { release = callback; } });
  URL.createObjectURL = value => { blob = value; return "blob:snapshot"; };
  URL.revokeObjectURL = value => state.push(`revoke:${value}`);
});
afterEach(() => {
  for (const [key, descriptor] of originals) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor);
    else delete globalThis[key];
  }
  URL.createObjectURL = createUrl;
  URL.revokeObjectURL = revokeUrl;
});
const chain = messages => ({
  id: "saved-conversation", agent_key: "haru", title: "Chat", version: 3,
  updated_at: "2026-10-23T12:00:00Z", messages,
});
const saved = { role: "user", content: "Confirmed saved note", created_at: "2026-10-23T12:00:00Z", attachment_ids: [], resource_ids: [], sources: [] };
function render(messages, extra = {}) {
  const tree = loadMenu()({ chain: chain(messages), agentName: "Haru", onSearch() {}, searchDisabled: false, ...extra });
  const menu = tree.props.children[0];
  return { tree, menu, item: label => menu.props.items.find(item => item.label === label) };
}

test("one labelled chat menu offers Search this chat and Download chat", () => {
  let searched = 0;
  const view = render([saved], { onSearch: () => searched++ });
  assert.equal(view.menu.type, "ActionMenu");
  assert.equal(view.menu.props.label, "Chat options");
  assert.equal(view.menu.props.showLabel, undefined);
  assert.deepEqual(Array.from(view.menu.props.items, item => item.label), ["Search this chat", "Download chat"]);
  view.item("Search this chat").onSelect();
  assert.equal(searched, 1);
  assert.equal(render([saved], { searchDisabled: true }).item("Search this chat").disabled, true);
});

test("download is disabled for empty or hidden-only history", () => {
  for (const messages of [[], [{ ...saved, role: "tool" }]]) {
    const download = render(messages).item("Download chat");
    assert.equal(download.disabled, true);
    assert.equal(download.title, "No messages yet");
    download.onSelect();
    assert.deepEqual(state, []);
    assert.deepEqual(updates, []);
  }
});

test("download saves the confirmed snapshot named after the agent and today's date, then releases the URL", async () => {
  const download = render([saved]).item("Download chat");
  assert.equal(download.disabled, false);
  download.onSelect();
  assert.equal(blob.type, "text/markdown;charset=utf-8");
  assert.ok((await blob.text()).includes(saved.content));
  assert.equal(link.download, chatFileName("Haru", new Date()));
  assert.match(link.download, /^Haru chat \d{4}-\d{2}-\d{2}\.md$/);
  assert.equal(link.href, "blob:snapshot");
  assert.deepEqual(state, ["append", "click", "remove"]);
  assert.deepEqual(updates, [""]);
  release();
  assert.equal(state.at(-1), "revoke:blob:snapshot");
});

test("a failed download shows a plain problem with Try again and cleans up", () => {
  const download = render([saved]).item("Download chat");
  link.click = () => { throw new Error("Download failed"); };
  download.onSelect();
  const shown = updates.at(-1);
  assert.ok(problem.isRetryable(shown));
  assert.equal(problem.describeProblem(shown.cause).message, "Can't download this chat.");
  assert.deepEqual(state, ["append", "remove"]);
  release();
  assert.equal(state.at(-1), "revoke:blob:snapshot");
  link.click = () => state.push("click");
  shown.retry();
  assert.ok(state.includes("click"));
});

test("Chat passes saved history to export while its draft and optimistic outgoing message remain separate", () => {
  const snapshot = chain([saved]);
  const outgoing = { ...saved, id: "unconfirmed", content: "Still sending" };
  let slot = 0;
  const jsx = (type, props) => ({ type, props });
  const modules = {
    react: {
      Fragment: "Fragment", useEffect() {}, useLayoutEffect() {}, useCallback: callback => callback,
      useRef: current => ({ current }),
      useState: initial => [slot++ === 10 ? outgoing : typeof initial === "function" ? initial() : initial, () => {}],
    },
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "lucide-react": {},
    "react-router": { Link: "Link" },
    "./Markdown": { default: "Markdown" },
    "./Composer": { default: "Composer", readiness: () => ({ chat: true, storage: true }) },
    "./Pet.tsx": { default: "Pet", useMood: () => ["idle", () => {}] },
    "./attachments": { ChatAttachments: class { entries = []; } },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./ChatStatusLine": { default: "ChatStatusLine" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./ChatComposer": { useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": problem,
    "./SaveChatResult": {},
    "./AgentCard": {}, "./ChatMenu": { default: "ChatMenu" }, "./ChatWelcome": { default: "ChatWelcome" }, "./chatActions": chatActions,
    "./presence": { activeLabel: () => "" }, "./PetContext": { useAgentPet: () => null },
    "./api": {}, "./uuid": {},
    "./agentRuns": agentRuns,
    "./dreaming": {
      sleepPresenceLabel: () => null,
      wakeAgentEarly: async () => ({ woken: true, interrupted_run_id: null, status: { phase: "awake" } }),
      wakeReactionForTransition: () => null,
    },
    "./routines": { resolveChatPetRestingMood: () => "idle" },
    "./outbox": outbox,
  };
  const exports = {};
  const { outputText } = ts.transpileModule(readFileSync(new URL("./Chat.tsx", import.meta.url), "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  });
  runInNewContext(outputText, {
    exports, require: name => { assert.ok(name in modules, name); return modules[name]; },
    sessionStorage: { getItem: key => key === outbox.chatStorageKeys("haru", snapshot.id).draft ? "Unsent draft" : null },
  });
  const tree = exports.default({ agentKey: "haru", agentName: "Haru", chain: snapshot, status: null, onEditPersona() {} });
  function elements(node) {
    return !node || typeof node !== "object" ? [] : [node, ...[node.props?.children].flat(Infinity).flatMap(elements)];
  }
  const nodes = elements(tree);
  assert.ok(nodes.some(node => node.type === "article" && node.props.className.includes("sending")));
  assert.equal(nodes.find(node => node.type === "Composer").props.value, "Unsent draft");
  const download = nodes.find(node => node.type === "ChatMenu");
  assert.equal(download.props.chain, snapshot);
  assert.deepEqual(download.props.chain.messages, [saved]);
});
