import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";
import * as chatActions from "./chatActions.ts";
import * as agentRuns from "./agentRuns.ts";
import * as outbox from "./outbox.ts";
import * as problem from "./problem.ts";
import { resolveChatPetState } from "./petExpression.ts";

const routinesExports = {};
runInNewContext(
  ts.transpileModule(readFileSync(new URL("./routines.ts", import.meta.url), "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS },
  }).outputText,
  {
    exports: routinesExports,
    require: name => {
      if (name === "./api") return { agentPath: key => `/agents/${key}`, resolveKadanApiUrl: path => `/kadan/api${path}`, api: async () => null };
      throw new Error(`Unexpected import ${name}`);
    },
  },
);

const dreamingSource = ts.transpileModule(
  readFileSync(new URL("./dreaming.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;

const source = ts.transpileModule(
  readFileSync(new URL("./Chat.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;
const chain = { id: "conversation", version: 1, messages: [] };
const message = (id, role, content) => ({
  id, role, content, created_at: "2026-10-23T10:00:00Z", resource_ids: [], attachment_ids: [], sources: [],
});
const run = (id, status, error = null, trigger_message_id = null, read_at = null) => ({
  id, status, error, trigger_message_id, read_at, conversation_id: chain.id, created_at: "2026-10-23T10:00:00Z",
});
const settle = () => new Promise(resolve => setImmediate(resolve));

// Exercise Chat's poll, send, Stop and AgentCard handlers with in-memory hooks and API boundaries.
async function chat(initialRuns, initialConversation = chain, storedPending = null, callOptions = {}) {
  const slots = [], effects = [], timers = [], requests = [], agentNames = [], reactions = [];
  const settingsOpened = [];
  const petEdits = [];
  const storage = callOptions.storage ?? new Map();
  if (storedPending) storage.set(outbox.chatStorageKeys("guide", initialConversation.id).pending, JSON.stringify(storedPending));
  const attachments = { ready: true, entries: [], start() {}, stop() {},
    ids() { return this.entries.map(item => item.id); },
    removeMany(ids) { this.entries = this.entries.filter(item => !ids.includes(item.id)); },
  };
  let cursor = 0, tree, snapshotRuns = initialRuns, snapshotAgentName = null, snapshotExtra = {}, sendResponse, replacementResponse;
  let selectedChain = initialConversation;
  let currentStatus = callOptions.status ?? null;
  const react = {
    Fragment: "Fragment",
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
    useCallback: callback => callback,
    useEffect(effect, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!previous || dependencies.some((value, i) => value !== previous.dependencies[i])) {
        const slot = slots[index] = { dependencies };
        effects.push(() => {
          previous?.cleanup?.();
          slot.cleanup = effect();
        });
      }
    },
    useLayoutEffect() {},
  };
  const jsx = (type, props) => ({ type, props });
  const recordReaction = reaction => reactions.push(reaction);
  const apiModule = {
    agentPath: key => `/agents/${key}`,
    resolveKadanApiUrl: path => `/kadan/api${path}`,
    async api(path, body, method) {
      requests.push({ path, body, method });
      if (path === `/agents/guide/conversations/${selectedChain.id}/runs`) {
        if (body) return sendResponse;
        if (replacementResponse) return replacementResponse;
        return { runs: snapshotRuns, images: [], conversation: selectedChain, ...(snapshotAgentName ? { agent_name: snapshotAgentName } : {}), ...snapshotExtra };
      }
      if (path === `/agents/guide/conversations/${selectedChain.id}/notes`) return sendResponse;
      if (path === "/agents/guide/dreaming/wake") {
        return {
          woken: true,
          interrupted_run_id: null,
          status: {
            agent_key: "guide",
            enabled: true,
            phase: "awake",
            active_stage: null,
            active_run_id: null,
            active_run_status: null,
            timezone: "UTC",
            next_bedtime_at: null,
            next_bedtime_local: null,
            next_wake_at: null,
            next_wake_local: null,
            sleep_window_start: null,
            sleep_window_end: null,
            minutes_until_bedtime: null,
            queued_message_count: 0,
            deferred: false,
            woken_early: true,
            web_curiosity_enabled: true,
          },
        };
      }
      if (path.endsWith("/cancel")) {
        const id = path.split("/").at(-2);
        return { ...snapshotRuns.find(item => item.id === id), status: "cancelled" };
      }
      assert.fail(`Unexpected API call: ${path}`);
    },
  };
  const dreamingExports = {};
  runInNewContext(dreamingSource, {
    exports: dreamingExports,
    URLSearchParams,
    require: name => {
      if (name === "./api") return apiModule;
      throw new Error(`Unexpected dreaming import ${name}`);
    },
  });
  const modules = {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "lucide-react": {},
    "react-router": { Link: "Link" },
    "./Markdown": { default: "Markdown" },
    "./Composer": { default: "Composer", readiness: () => ({ chat: true, storage: true, ...callOptions.ready }) },
    "./Pet.tsx": { default: "Pet", useMood: (resting, options) => {
      const state = resolveChatPetState(resting, options, Date.now());
      return [state, recordReaction, state];
    } },
    "./AgentCard": { default: "AgentCard" },
    "./ChatMenu": { default: "ChatMenu" }, "./ChatWelcome": { default: "ChatWelcome" }, "./chatActions": chatActions,
    "./PetContext": { useAgentPet: () => null },
    "./presence": { activeLabel: () => "Not active yet" },
    "./agentRuns": agentRuns,
    "./dreaming": dreamingExports,
    "./routines": routinesExports,
    "./outbox": outbox,
    "./attachments": { ChatAttachments: class { constructor() { return attachments; } } },
    "./uuid": { randomUuid: () => "sent-message" },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./ChatStatusLine": { default: "ChatStatusLine" },
    "./ChatComposer": { useUndoDiscard: restore => {
      const [held, hold] = react.useState(null);
      return {
        discard: value => hold({ value }),
        clear: () => hold(null),
        notice: held ? { onUndo: () => { hold(null); restore(held.value); }, onDismiss: () => hold(null) } : null,
      };
    } },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": problem,
    "./SaveChatResult": { default: "SaveChatResult" },
    "./api": apiModule,
  };
  const exports = {};
  const timerDelays = [];
  runInNewContext(source, {
    exports,
    ResizeObserver: class { observe() {} disconnect() {} },
    require: name => { assert.ok(name in modules, name); return modules[name]; },
    sessionStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
    setTimeout: (callback, delay) => { timerDelays.push(delay); return timers.push(callback); }, clearTimeout() {},
    setInterval: () => 0, clearInterval() {},
  });
  function render() {
    cursor = 0;
    tree = exports.default({
      agentKey: "guide", agentName: "Guide", chain: selectedChain, status: currentStatus,
      entrance: "idle", onChange(value) { selectedChain = value; }, onBusy() {}, onEditPet() { petEdits.push(true); },
      onAgentName(name) { agentNames.push(name); },
      onOpenSettings(section, view) { settingsOpened.push(view ?? null); callOptions.onOpenSettings?.(section); },
      blocked: false, refreshStatus: async () => {}, onOpenSpace: callOptions.onOpenSpace,
    });
    effects.splice(0).forEach(effect => effect());
  }
  function elements(node = tree) {
    if (!node || typeof node !== "object") return [];
    return [node, ...[node.props?.children, node.props?.actions, node.props?.action, node.props?.problem].flat(Infinity).flatMap(child => elements(child ?? null))];
  }
  render();
  await settle();
  render();
  return {
    render, requests, storage, attachments, timerDelays, agentNames,
    settingsOpened,
    petEdits,
    streamingMessages: () => elements()
      .filter(node => node.type === "article" && typeof node.props?.className === "string" && node.props.className.includes("streaming"))
      .map(node => elements(node).find(child => child.type === "Markdown")?.props?.children ?? ""),
    reactions,
    petMood: () => elements().find(node => node.type === "Pet")?.props.state,
    clickPet(detail) {
      elements().find(node => node.props?.["aria-label"] === "Open Guide’s card").props.onClick({ detail });
      render();
    },
    card() {
      this.clickPet(1);
      return elements().find(node => node.type === "AgentCard").props;
    },
    attachmentIds: () => elements().filter(node => typeof node.type === "function" && node.type.name === "Attachment").map(node => node.props.id),
    savedResults: () => elements().filter(node => node.type === "SaveChatResult").map(node => node.props),
    retry: () => elements().find(node => node.type === "Composer").props.unsent.onRetry(),
    unsent: () => elements().find(node => node.type === "Composer").props.unsent,
    discarded: () => elements().find(node => node.type === "Composer").props.discarded,
    notices: () => {
      const line = elements().find(node => node.type === "Composer").props.statusLine?.props.status;
      return line ? [line.text] : [];
    },
    alerts: () => elements().filter(node => node.props?.role === "alert").map(node => node.props.children[0]),
    problems: () => elements().filter(node => node.type === "ProblemMessage" && problem.hasProblem(node.props.error))
      .map(node => problem.describeProblem(node.props.error, node.props.about)),
    receipts: () => elements().filter(node => node.props?.className === "receipt").map(node => node.props.children),
    timeBreaks: () => elements()
      .filter(node => node.props?.className === "time-break" && node.props?.role === "separator")
      .map(node => elements(node).find(child => child.type === "time")?.props?.children ?? ""),
    petState: () => elements().find(node => node.type === "Pet")?.props?.state ?? null,
    composer: () => elements().find(node => node.type === "Composer").props,
    elements: () => elements(),
    statusLine: () => elements().find(node => node.type === "Composer").props.statusLine.props,
    liveRegions: () => elements().filter(node => node.props?.role === "status"),
    setStatus(next) {
      currentStatus = next;
      render();
    },
    async poll(runs, conversation = selectedChain, agentName = null, extra = {}) {
      snapshotRuns = runs;
      selectedChain = conversation;
      snapshotAgentName = agentName;
      snapshotExtra = extra;
      assert.ok(timers.length, "poll schedules its next snapshot");
      await timers.shift()();
      render();
    },
    holdSend() {
      let resolve;
      sendResponse = new Promise((done, fail) => { resolve = done; resolve.reject = fail; });
      return resolve;
    },
    replaceConversation(value) {
      let resolve, reject;
      replacementResponse = new Promise((done, fail) => { resolve = done; reject = fail; });
      reject.resolve = resolve;
      selectedChain = value;
      render();
      return reject;
    },
  };
}

test("failed responses never show a failure notice in chat", async () => {
  const failed = run("previous", "failed", "The agent requested multiple actions in a single step.");
  const view = await chat([failed]);
  assert.deepEqual(view.notices(), []);
  await view.poll([run("latest-stop", "cancelled"), run("latest-failure", "failed", "Context limit reached")]);
  assert.deepEqual(view.notices(), []);
});

test("cancelled notice clears once newer queued, running or completed responses arrive", async () => {
  const previous = run("previous", "cancelled");
  const view = await chat([previous]);
  assert.deepEqual(view.notices(), ["Reply stopped."]);
  for (const next of ["queued", "running", "completed"]) {
    await view.poll([previous, run("newer", next)]);
    assert.ok(!view.notices().some(text => /failed|stopped/.test(text)));
  }
});

test("sending another message clears the stopped notice", async () => {
  const view = await chat([run("previous", "cancelled")]);
  const finishSend = view.holdSend();
  view.composer().onChange("Try another question");
  view.render();
  view.composer().onSend(true);
  view.render();
  assert.equal(view.composer().sending, true);
  assert.ok(!view.notices().some(text => /failed|stopped/.test(text)));
  finishSend({
    run: run("newer", "queued"),
    conversation: { ...chain, version: 2, messages: [message("sent-message", "user", "Try another question")] },
  });
  await settle();
  view.render();
  assert.equal(view.composer().sending, false);
  assert.ok(!view.notices().some(text => /failed|stopped/.test(text)));
});

test("only the current stop is repeated beside Messages; failed runs stay hidden", async () => {
  const view = await chat([
    run("old-failure", "failed", "Old error"), run("old-stop", "cancelled"),
    run("latest-failure", "failed", "Current error"), run("latest-stop", "cancelled"),
  ]);
  assert.deepEqual(view.notices(), ["Reply stopped."]);
  await view.poll([
    run("latest-stop", "cancelled"), run("latest-failure", "failed"),
  ]);
  assert.deepEqual(view.notices(), []);
});

test("Stop updates queued and running responses", async () => {
  const view = await chat([
    run("failed", "failed", "Context limit reached"), run("running", "running"), run("queued", "queued"),
  ]);
  view.composer().onStop();
  await settle();
  view.render();
  assert.deepEqual(view.notices(), ["Reply stopped."]);
  assert.equal(view.composer().onStop, undefined);
  assert.deepEqual(view.requests.filter(item => item.path.endsWith("/cancel")).map(item => item.path), [
    "/agents/guide/runs/running/cancel", "/agents/guide/runs/queued/cancel",
  ]);
});

test("active and successful histories show no failure or stopped outcome", async () => {
  const view = await chat([run("done", "completed"), run("queued", "queued")]);
  assert.deepEqual(view.notices(), ["Guide is getting ready…"]);
  await view.poll([run("done", "completed")]);
  assert.deepEqual(view.notices(), []);
});

test("replacing the conversation hides its old outcomes while the new poll waits or fails", async () => {
  const view = await chat([run("failed", "failed", "Old error"), run("stopped", "cancelled")]);
  assert.equal(view.notices().length, 1);
  const failPoll = view.replaceConversation({ ...chain, id: "replacement" });
  assert.equal(view.requests.at(-1).path, "/agents/guide/conversations/replacement/runs");
  assert.deepEqual(view.notices(), []);
  failPoll(new Error("Storage offline"));
  await settle();
  view.render();
  assert.deepEqual(view.notices(), []);
  assert.deepEqual(view.problems(), [{ message: "Something went wrong.", detail: "Storage offline" }]);
});

for (const generate of [true, false]) {
  test(`${generate ? "queued message B" : "saved note"} stays Delivered when an older response A arrives later`, async () => {
    const first = message("first", "user", "Question A");
    const view = await chat([run("A", "running", null, first.id, "2026-10-23T10:00:01Z")], { ...chain, messages: [first] });
    const finishSend = view.holdSend();
    const content = generate ? "    Question B\n" : "    A note for later\n";
    view.composer().onChange(content);
    view.render();
    view.composer().onSend(generate);
    view.render();
    assert.deepEqual(view.receipts(), ["Sending…"]);
    assert.equal(view.requests.at(-1).path, `/agents/guide/conversations/conversation/${generate ? "runs" : "notes"}`);
    assert.equal(view.requests.at(-1).body.content, content);
    assert.equal("references" in view.requests.at(-1).body, false);
    assert.equal("persona_id" in view.requests.at(-1).body, false);
    const saved = { ...chain, version: 2, messages: [first, message("sent-message", "user", content)] };
    const queued = run("B", "queued", null, "sent-message");
    finishSend(generate ? { run: queued, conversation: saved } : saved);
    await settle();
    view.render();
    assert.deepEqual(view.receipts(), ["Delivered"]);
    await view.poll(generate ? [run("A", "completed", null, first.id), queued] : [run("A", "completed", null, first.id)], {
      ...saved, version: 3, messages: [...saved.messages, message("reply-A", "assistant", "Reply to question A")],
    });
    assert.deepEqual(view.receipts(), ["Delivered"]);
    assert.equal(view.composer().sending, false);
  });
}

test("confirmed messages transition Delivered → Read without cold-start flicker and show Reading… during prefill", async () => {
  const question = message("question", "user", "A saved question");
  const coldStatus = {
    tsuchi: { state: "ready", message: "" },
    hikari: { state: "ready", message: "", model_id: "inkling-2-mini-iq4-nl", model_state: "unloaded", inference_stage: null },
  };
  const view = await chat(
    [run("answer", "queued", null, question.id)],
    { ...chain, messages: [question] },
    null,
    { status: coldStatus },
  );
  assert.deepEqual(view.receipts(), ["Delivered"]);
  // Claimed in prepare() before stream opens: stays Delivered even before /status refreshes.
  await view.poll([run("answer", "running", null, question.id, null)], { ...chain, version: 1, messages: [question] });
  assert.deepEqual(view.receipts(), ["Delivered"]);
  // Stream opens while cold model is still unloaded / loading: still Delivered (no flicker).
  await view.poll([run("answer", "running", null, question.id, "2026-10-23T10:00:01Z")], { ...chain, version: 1, messages: [question] });
  assert.deepEqual(view.receipts(), ["Delivered"]);
  view.setStatus({
    ...coldStatus,
    hikari: { ...coldStatus.hikari, model_state: "loading", inference_stage: null },
  });
  assert.deepEqual(view.receipts(), ["Delivered"]);
  assert.deepEqual(view.notices(), ["Guide is getting ready…"]);
  // Model finishes loading and begins prompt prefill: flips cleanly once to Read + Reading….
  view.setStatus({
    ...coldStatus,
    hikari: { ...coldStatus.hikari, model_state: "ready", inference_stage: "reading" },
  });
  assert.deepEqual(view.receipts(), ["Read"]);
  assert.deepEqual(view.notices(), ["Guide is replying…"]);
  // Normal completion persists Read.
  await view.poll([run("answer", "completed", null, question.id, "2026-10-23T10:00:01Z")], {
    ...chain, version: 2, messages: [question, message("reply", "assistant", "An answer")],
  });
  assert.deepEqual(view.receipts(), ["Read"]);
});

test("switching conversations withholds stale receipt until the new runs snapshot loads", async () => {
  const first = message("first", "user", "Question A");
  const view = await chat([run("A", "completed", null, first.id)], { ...chain, messages: [first] });
  assert.deepEqual(view.receipts(), ["Read"]);
  const failPoll = view.replaceConversation({
    ...chain, id: "replacement", messages: [message("other", "user", "Already read elsewhere")],
  });
  // Before the new conversation's runs snapshot arrives, no false Delivered flash is shown.
  assert.deepEqual(view.receipts(), []);
  failPoll.resolve({
    runs: [{ ...run("B", "completed", null, "other"), conversation_id: "replacement" }],
    images: [],
    conversation: { ...chain, id: "replacement", messages: [message("other", "user", "Already read elsewhere")] },
  });
  await settle();
  view.render();
  assert.deepEqual(view.receipts(), ["Read"]);
});

test("assistant-only history has no user delivery receipt", async () => {
  const view = await chat([], { ...chain, messages: [message("reply", "assistant", "Hello")] });
  assert.deepEqual(view.receipts(), []);
});

test("note submission snapshots ordered attachments separately from upload confirmation", async () => {
  const view = await chat([]);
  view.attachments.entries = [{ id: "file-b" }, { id: "file-a" }];
  const finish = view.holdSend();
  view.composer().onChange("Keep these files");
  view.render();
  view.composer().onSend(false);
  view.render();
  const request = view.requests.find(request => request.body);
  assert.equal(request.path, "/agents/guide/conversations/conversation/notes");
  assert.deepEqual(Array.from(request.body.attachment_ids), ["file-b", "file-a"]);
  assert.deepEqual(view.attachmentIds(), ["file-b", "file-a"]);
  const key = outbox.chatStorageKeys("guide", chain.id).pending;
  assert.deepEqual(JSON.parse(view.storage.get(key)).attachment_ids, ["file-b", "file-a"]);
  assert.deepEqual(view.attachments.entries, []);
  finish({ ...chain, version: 2, messages: [message("sent-message", "user", "Keep these files")] });
  await settle();
  view.render();
  assert.equal(view.storage.has(key), false);
});

test("failed run retry keeps original attachments while newer uploads remain unresolved", async () => {
  const view = await chat([]);
  view.attachments.entries = [{ id: "file-b" }, { id: "file-a" }];
  const fail = view.holdSend();
  view.composer().onChange("Read these files");
  view.render();
  view.composer().onSend(true);
  const original = view.requests.find(request => request.body).body;
  assert.deepEqual(Array.from(original.attachment_ids), ["file-b", "file-a"]);
  fail.reject(new Error("Lost send response"));
  await settle();
  view.attachments.entries = [{ id: "new-file" }];
  view.attachments.ready = false;
  view.render();
  view.composer().onChange("New draft");
  view.render();
  const finish = view.holdSend();
  view.retry();
  const retry = view.requests.filter(request => request.body).at(-1).body;
  assert.deepEqual(JSON.parse(JSON.stringify(retry)), JSON.parse(JSON.stringify(original)));
  assert.deepEqual(view.attachments.entries, [{ id: "new-file" }]);
  view.render();
  assert.equal(view.composer().value, "New draft");
  finish({ run: run("queued", "queued"), conversation: { ...chain, version: 2, messages: [message("sent-message", "user", "Read these files")] } });
  await settle();
});

test("new sends with unresolved attachments cannot submit", async () => {
  const view = await chat([]);
  view.attachments.ready = false;
  view.composer().onChange("Wait for upload");
  view.render();
  view.composer().onSend(false);
  view.render();
  assert.equal(view.requests.filter(request => request.body).length, 0);
  assert.ok(view.problems().some(({ message }) => /Wait for your files to upload/.test(message)));
});

test("reloaded retry preserves attachments independently of the draft", async () => {
  for (const attachment_ids of [undefined, ["saved-b", "saved-a"]]) {
    const pending = { id: "earlier", content: "Continue", generate: true, ...(attachment_ids && { attachment_ids }) };
    const view = await chat([], chain, pending);
    view.attachments.entries = [{ id: "draft-file" }];
    const finish = view.holdSend();
    view.retry();
    const request = view.requests.find(request => request.body).body;
    assert.equal(request.message_id, "earlier");
    assert.equal("persona_id" in request, false);
    assert.deepEqual(Array.from(request.attachment_ids), attachment_ids ?? []);
    assert.deepEqual(view.attachments.entries, [{ id: "draft-file" }]);
    finish({ run: run("queued", "queued"), conversation: { ...chain, version: 2, messages: [message("earlier", "user", "Continue")] } });
    await settle();
  }
});

test("only saved assistant replies with text offer saving in the current agent and conversation", async () => {
  const reply = message("reply", "assistant", "Useful reply");
  const view = await chat([], { ...chain, messages: [
    message("user", "user", "Question"), reply,
    message("empty", "assistant", " "), message("tool", "tool", "Tool result"),
  ] });
  const controls = view.savedResults();
  assert.equal(controls.length, 1);
  assert.equal(controls[0].agentKey, "guide");
  assert.equal(controls[0].conversationId, chain.id);
  assert.equal(controls[0].message, reply);
});

test("replies link to Space, and message footers show no internal ids", async () => {
  const openSpace = () => {};
  const reply = { ...message("reply", "assistant", "Useful reply"), resource_ids: ["1a2b3c4d-5e6f"] };
  const view = await chat([], { ...chain, messages: [reply] }, null, { onOpenSpace: openSpace });
  assert.equal(view.savedResults()[0].onOpenSpace, openSpace);
  assert.equal(JSON.stringify(view.elements()).includes("Resource"), false);
  assert.equal(view.elements().some(node => node.type === "footer"), false);
});

test("a new chat says hello with starters that fill the message box, and no Edit pet link", async () => {
  const view = await chat([]);
  const welcome = view.elements().find(node => node.type === "ChatWelcome");
  assert.equal(welcome.props.name, "Guide");
  assert.equal(view.elements().some(node => node.type === "button" && node.props.children === "Edit pet"), false);
  const focused = [];
  view.composer().inputRef.current = { focus: () => focused.push(true) };
  welcome.props.onPick(chatActions.CHAT_STARTERS[0]);
  view.render();
  assert.equal(view.composer().value, "What can you help me with?");
  assert.equal(focused.length, 1);
  const notReady = await chat([], chain, null, { ready: { chat: false } });
  assert.equal(notReady.elements().find(node => node.type === "ChatWelcome").props.onPick, undefined);
});

test("agent card links to Settings and to memories, with no Activity panel or other actions", async () => {
  const view = await chat([], chain, null, { ready: { storage: true, chat: false } });
  const card = view.card();
  assert.equal("activity" in card, false);
  assert.equal(card.onRename, undefined);
  assert.equal(card.onEditPersona, undefined);
  assert.equal(card.onDelete, undefined);
  card.onOpenSettings();
  card.onSeeMemories();
  assert.deepEqual(view.settingsOpened, [null, "memories"]);
});

test("agent card always offers Change pet, wired to the pet editor", async () => {
  const view = await chat([], chain, null, { ready: { storage: true, chat: false } });
  const card = view.card();
  assert.equal(typeof card.onEditPet, "function");
  card.onEditPet();
  assert.equal(view.petEdits.length, 1);
});

test("live streaming drafts render before completion and clear once the final reply is saved", async () => {
  const view = await chat([{ ...run("r1", "running"), draft: "Hello " }]);
  assert.deepEqual(view.streamingMessages(), ["Hello "]);
  assert.equal(view.savedResults().length, 0);
  assert.equal(view.timerDelays.at(-1), 350);

  await view.poll([{ ...run("r1", "running"), draft: "Hello world!" }]);
  assert.deepEqual(view.streamingMessages(), ["Hello world!"]);
  assert.equal(view.savedResults().length, 0);

  await view.poll(
    [run("r1", "completed")],
    { ...chain, version: 2, messages: [message("m1", "assistant", "Hello world!")] },
  );
  assert.deepEqual(view.streamingMessages(), []);
  assert.equal(view.savedResults().length, 1);
  assert.equal(view.timerDelays.at(-1), 2000);
});

test("inactivity over 30 minutes inserts a time separator bar while shorter gaps do not", async () => {
  const now = new Date();
  const base = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 10, 0, 0);
  const at = minutes => new Date(base.getTime() + minutes * 60_000).toISOString();
  const view = await chat([], {
    ...chain,
    messages: [
      { ...message("m1", "user", "First"), created_at: at(0) },
      { ...message("m2", "assistant", "Quick reply"), created_at: at(10) },
      { ...message("m3", "user", "Within 30 minutes"), created_at: at(30) },
      { ...message("m4", "user", "After 31 minutes"), created_at: at(61) },
    ],
  });
  const breaks = view.timeBreaks();
  assert.equal(breaks.length, 2);
  assert.match(breaks[0], /10:00 am/);
  assert.match(breaks[1], /11:01 am/);
});

test("polling forwards updated agent_name so self-renaming updates the UI live", async () => {
  const view = await chat([]);
  assert.deepEqual(view.agentNames, []);
  await view.poll([], chain, "Mi");
  assert.deepEqual(view.agentNames, ["Mi"]);
});

test("heartbeat_pulsing briefly plays the pet waiting animation while idle and yields to active chat work", async () => {
  const readyStatus = {
    tsuchi: { state: "ready", message: "Connected" },
    hikari: { state: "ready", message: "Ready", model_id: "inkling-2-mini-iq4-nl", model_state: "ready" },
  };
  const view = await chat([], chain, null, { status: readyStatus });
  assert.equal(view.petState(), "idle");

  await view.poll([], chain, null, { heartbeat_pulsing: true });
  assert.equal(view.petState(), "waiting");

  // Active running chat overrides the subtle heartbeat pulse.
  await view.poll([run("r1", "running")], chain, null, { heartbeat_pulsing: true });
  assert.equal(view.petState(), "running");

  // Once chat finishes and heartbeat pulse ends, pet returns to idle.
  await view.poll([run("r1", "completed")], chain, null, { heartbeat_pulsing: false });
  assert.equal(view.petState(), "idle");
});

test("a second pet click pats the idle pet without closing the Agent Card", async () => {
  const view = await chat([]);
  assert.ok(view.card());
  view.clickPet(2);
  assert.equal(view.reactions.at(-1), "happy");
});

test("Edit puts an unsent message and its files back in the draft", async () => {
  const pending = {
    id: "earlier", content: "Continue", generate: true,
    attachment_ids: ["saved-a"], attachments: [{ id: "saved-a", name: "notes.txt", size: 4 }],
  };
  const view = await chat([], chain, pending);
  const restored = [];
  view.attachments.restore = items => restored.push(...items);
  view.composer().onChange("Draft");
  view.render();
  view.unsent().onEdit();
  view.render();
  assert.equal(view.composer().value, "Draft\nContinue");
  assert.deepEqual(restored, [{ id: "saved-a", name: "notes.txt", size: 4 }]);
  assert.equal(view.unsent(), null);
  assert.equal(view.storage.has(outbox.chatStorageKeys("guide", chain.id).pending), false);
});

test("discarding an unsent message can be undone", async () => {
  const pending = { id: "earlier", content: "Continue", generate: true };
  const view = await chat([], chain, pending);
  view.unsent().onDiscard();
  view.render();
  assert.equal(view.unsent(), null);
  assert.equal(view.storage.has(outbox.chatStorageKeys("guide", chain.id).pending), false);
  view.discarded().onUndo();
  view.render();
  assert.equal(view.unsent().content, "Continue");
  assert.equal(view.discarded(), null);
  assert.deepEqual(JSON.parse(view.storage.get(outbox.chatStorageKeys("guide", chain.id).pending)), pending);
});

test("an earlier unsent message from an unsaved chat sends here as a new message on Try again", async () => {
  const storage = new Map([["kadan.draft.guide.pending", JSON.stringify({ id: "lost", content: "Hello again", generate: true })]]);
  const view = await chat([], chain, null, { storage });
  assert.equal(view.unsent().content, "Hello again");
  const finish = view.holdSend();
  view.retry();
  const request = view.requests.find(request => request.body).body;
  assert.equal(request.content, "Hello again");
  assert.equal(request.message_id, "sent-message");
  assert.equal(storage.has("kadan.draft.guide.pending"), false);
  finish({ run: run("queued", "queued"), conversation: { ...chain, version: 2, messages: [message("sent-message", "user", "Hello again")] } });
  await settle();
});

test("chat that can't reply yet shows one plain line with a way to fix it, ahead of reply progress", async () => {
  let opened = 0;
  const status = {
    tsuchi: { state: "ready", message: "Connected" },
    hikari: { state: "model_required", message: "Download the model", model_id: null, download_state: "not_downloaded" },
  };
  const view = await chat([run("queued", "queued")], chain, null, { status, onOpenSettings: () => opened++ });
  assert.deepEqual(view.notices(), ["Guide needs its chat AI model before it can reply."]);
  const line = view.statusLine();
  assert.equal(line.status.fix, "set-up");
  assert.equal(line.status.detail, undefined);
  line.onFix();
  assert.equal(opened, 1);

  view.setStatus({ ...status, hikari: { ...status.hikari, download_state: "downloading" } });
  assert.deepEqual(view.notices(), ["Guide can chat as soon as its download finishes. Notes you leave now are kept."]);
  assert.equal(view.statusLine().status.fix, "progress");

  view.setStatus({ ...status, hikari: { ...status.hikari, state: "ready", model_state: "ready" } });
  await view.poll([run("running", "running")]);
  assert.deepEqual(view.notices(), ["Guide is replying…"]);
  assert.deepEqual(view.liveRegions().filter(node => node.props.className !== "receipt"), [],
    "reply progress is not repeated beside the pet or in the messages");
});

test("a picture in progress shows in the one status line with Stop picture", async () => {
  const view = await chat([]);
  await view.poll([], chain, null, { images: [{ id: "img", conversation_id: chain.id, status: "running", created_at: "2026-10-23T10:00:00Z" }] });
  assert.deepEqual(view.notices(), ["Making your picture…"]);
  assert.equal(view.statusLine().action.props.children, "Stop picture");
});

test("sleeping chat shows warm banner, keeps pet asleep/dreaming during queued messages, and wakes early with startled reaction", async () => {
  const view = await chat([]);
  await view.poll([run("queued-night", "queued")], chain, null, {
    sleep_phase: "sleeping",
    wake_at_local: "7:00 AM",
    dreaming_stage: "web_research",
  });
  assert.deepEqual(view.notices(), [
    "Guide is sleeping until 7:00 AM — messages will be read when they wake up. Scheduled routines still run.",
  ]);
  assert.equal(view.statusLine().status.tone, "sleep");
  assert.equal(view.statusLine().action.props.children, "Wake up early");
  assert.equal(view.petMood(), "reading");

  // Clicking Wake up early posts to /dreaming/wake, clears the sleeping banner, and startles the pet.
  await view.statusLine().action.props.onClick();
  await settle();
  view.render();
  assert.ok(view.requests.some(req => req.path === "/agents/guide/dreaming/wake" && req.method === "POST"));
  assert.ok(view.reactions.includes("startled"));
  assert.equal(view.statusLine().status?.tone === "sleep", false);
});

test("drowsy phase drives drowsy pet state and scheduled wake-up plays stretching reaction", async () => {
  const view = await chat([]);
  await view.poll([], chain, null, { sleep_phase: "drowsy", wake_at_local: "7:00 AM", dreaming_stage: null });
  assert.equal(view.petMood(), "drowsy");

  await view.poll([], chain, null, { sleep_phase: "sleeping", wake_at_local: "7:00 AM", dreaming_stage: null });
  assert.equal(view.petMood(), "sleeping");

  await view.poll([], chain, null, { sleep_phase: "awake", wake_at_local: null, dreaming_stage: null });
  assert.ok(view.reactions.includes("stretching"));
  assert.equal(view.petMood(), "idle");
});
