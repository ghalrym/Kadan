import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const regularChatLibSource = ts.transpileModule(
  readFileSync(new URL("./regularChat.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } },
).outputText;

const componentSource = ts.transpileModule(
  readFileSync(new URL("./RegularChatView.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022 } },
).outputText;

const settle = () => new Promise(resolve => setImmediate(resolve));

function elements(node) {
  if (!node || typeof node !== "object") return [];
  return [
    node,
    ...[node.props?.children, node.props?.problem, node.props?.notices, node.props?.status, node.props?.context]
      .flat(Infinity)
      .flatMap(child => elements(child ?? null)),
  ];
}

function textOf(node) {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  return [node.props?.children, node.props?.problem, node.props?.notices, node.props?.status]
    .flat(Infinity)
    .map(textOf)
    .join("");
}

function makeThread(overrides = {}) {
  return {
    id: "thread-1",
    agent_key: "mi",
    conversation_scope: "regular_chat",
    title: "New chat",
    external_source: null,
    external_id: null,
    memory_cursor: null,
    memory_cursor_seq: 0,
    message_count: 0,
    last_message_at: null,
    version: 1,
    created_at: "2026-12-07T10:00:00Z",
    updated_at: "2026-12-07T10:00:00Z",
    ...overrides,
  };
}

function makeMessage(overrides = {}) {
  return {
    id: "msg-1",
    thread_id: "thread-1",
    agent_key: "mi",
    seq: 1,
    role: "user",
    content: "Hello",
    created_at: "2026-12-07T10:01:00Z",
    attachment_ids: [],
    attachments: [],
    sources: [],
    external_id: null,
    ...overrides,
  };
}

function mountRegularChat(props = {}, mocks = {}) {
  const slots = [];
  const effects = [];
  let cursor = 0;
  let tree = null;
  const calls = {
    created: [],
    updated: [],
    deleted: [],
    newChat: 0,
    settings: [],
    api: [],
  };

  const regularChatLib = {};
  runInNewContext(regularChatLibSource, {
    exports: regularChatLib,
    URLSearchParams,
    TextDecoder,
    require(name) {
      if (name === "./api") {
        return {
          agentPath: key => `/agents/${key}`,
          resolveKadanApiUrl: path => `/kadan/api${path}`,
          ApiError: Error,
          api: async () => null,
        };
      }
      throw new Error(`Unexpected import ${name}`);
    },
  });

  const attachments = {
    ready: true,
    entries: [],
    start() {},
    stop() {},
    ids() { return this.entries.map(e => e.id); },
    add(files) {
      this.entries = [...this.entries, ...files.map((f, i) => ({ id: `att-${i + 1}`, name: f.name, size: f.size, status: "ready" }))];
    },
    removeMany(ids) {
      this.entries = this.entries.filter(e => !ids.includes(e.id));
    },
    restore(items) {
      this.entries = [...this.entries, ...items.map(i => ({ ...i, status: "ready" }))];
    },
  };

  const react = {
    Fragment: "Fragment",
    useState(initial) {
      const idx = cursor++;
      if (!(idx in slots)) slots[idx] = typeof initial === "function" ? initial() : initial;
      return [
        slots[idx],
        value => {
          slots[idx] = typeof value === "function" ? value(slots[idx]) : value;
        },
      ];
    },
    useRef(initial) {
      const idx = cursor++;
      return (slots[idx] ??= { current: initial });
    },
    useCallback: fn => fn,
    useEffect(effect, deps) {
      const idx = cursor++;
      const prev = slots[idx];
      if (!prev || !deps || deps.some((v, i) => v !== prev.deps?.[i])) {
        const slot = (slots[idx] = { deps });
        effects.push(() => {
          prev?.cleanup?.();
          slot.cleanup = effect();
        });
      }
    },
    useLayoutEffect() {},
  };

  const jsx = (type, p) => ({ type, props: p });
  const modules = {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./ActionMenu": { default: "ActionMenu" },
    "./attachments": {
      ATTACH_TITLE: "Attach files · up to 10 files",
      ChatAttachments: class {
        constructor() { return attachments; }
      },
    },
    "./AttachmentPicker": { default: "AttachmentPicker" },
    "./ChatComposer": { default: "ChatComposer" },
    "./ChatStatusLine": { default: "ChatStatusLine" },
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./Markdown": { default: "Markdown" },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./ui": { Loading: "Loading", Notice: "Notice" },
    "./uuid": { randomUuid: () => "client-msg-1" },
    "./regularChat": {
      ...regularChatLib,
      createRegularChat: async (...args) => {
        calls.api.push({ fn: "createRegularChat", args });
        return mocks.createRegularChat ? mocks.createRegularChat(...args) : makeThread();
      },
      getRegularChat: async (...args) => {
        calls.api.push({ fn: "getRegularChat", args });
        return mocks.getRegularChat ? mocks.getRegularChat(...args) : {
          thread: makeThread(),
          messages: [],
          total: 0,
          latest_seq: 0,
          has_more: false,
          next_after_seq: null,
          next_before_seq: null,
          active_turn: null,
        };
      },
      renameRegularChat: async (...args) => {
        calls.api.push({ fn: "renameRegularChat", args });
        return mocks.renameRegularChat ? mocks.renameRegularChat(...args) : makeThread({ title: args[2], version: 2 });
      },
      deleteRegularChat: async (...args) => {
        calls.api.push({ fn: "deleteRegularChat", args });
        return mocks.deleteRegularChat ? mocks.deleteRegularChat(...args) : undefined;
      },
      cancelRegularChatTurn: async (...args) => {
        calls.api.push({ fn: "cancelRegularChatTurn", args });
        return mocks.cancelRegularChatTurn ? mocks.cancelRegularChatTurn(...args) : { id: args[2], status: "cancelled" };
      },
      streamRegularChatMessage: async (...args) => {
        calls.api.push({ fn: "streamRegularChatMessage", args });
        return mocks.streamRegularChatMessage ? mocks.streamRegularChatMessage(...args) : undefined;
      },
      subscribeRegularChatEvents: async (...args) => {
        calls.api.push({ fn: "subscribeRegularChatEvents", args });
        return mocks.subscribeRegularChatEvents ? mocks.subscribeRegularChatEvents(...args) : undefined;
      },
    },
  };

  const exports = {};
  runInNewContext(componentSource, {
    exports,
    AbortController,
    require(name) {
      assert.ok(name in modules, `Missing mock for ${name}`);
      return modules[name];
    },
  });

  const RegularChat = exports.default;
  let currentProps = {
    agentKey: "mi",
    threadId: null,
    status: {
      tsuchi: { state: "ready", message: "Ready" },
      hikari: { state: "ready", message: "Ready", model_id: "inkling-2-mini-iq4-nl" },
    },
    onThreadCreated: t => calls.created.push(t),
    onThreadUpdated: t => calls.updated.push(t),
    onThreadDeleted: id => calls.deleted.push(id),
    onNewChat: () => { calls.newChat += 1; },
    onOpenSettings: section => calls.settings.push(section),
    ...props,
  };

  async function render(nextProps) {
    if (nextProps) currentProps = { ...currentProps, ...nextProps };
    cursor = 0;
    tree = RegularChat(currentProps);
    while (effects.length > 0) {
      const fn = effects.shift();
      fn();
    }
    await settle();
    cursor = 0;
    tree = RegularChat(currentProps);
    return tree;
  }

  return { render, getTree: () => tree, calls, attachments };
}

test("brand-new RegularChat is neutral (no pet/persona chrome), auto-creates thread on first send, and streams SSE reply", async () => {
  const createdThread = makeThread({ id: "thread-new", title: "New chat", version: 1 });
  const savedThread = makeThread({ id: "thread-new", title: "New chat", version: 2, message_count: 1 });
  const titledThread = makeThread({ id: "thread-new", title: "Photosynthesis basics", version: 3, message_count: 2 });
  const userMsg = makeMessage({ id: "client-msg-1", thread_id: "thread-new", seq: 1, role: "user", content: "Explain photosynthesis" });
  const assistantMsg = makeMessage({
    id: "asst-1",
    thread_id: "thread-new",
    seq: 2,
    role: "assistant",
    content: "Plants convert **light** into chemical energy.",
    sources: [{ label: "Biology Guide", url: "https://example.com/bio" }],
  });

  let emitEvent = null;
  let resolveStream = null;
  const view = mountRegularChat(
    { threadId: null },
    {
      createRegularChat: async () => createdThread,
      streamRegularChatMessage: async (_key, _tid, _input, handlers) => {
        emitEvent = handlers.onEvent;
        await new Promise(resolve => { resolveStream = resolve; });
      },
    },
  );

  let tree = await view.render();
  const initialNodes = elements(tree);
  // Strictly neutral: no Pet, no AgentCard, no ChatWelcome, no companion perch.
  assert.equal(initialNodes.some(n => n.type === "Pet" || n.type === "AgentCard" || n.type === "ChatWelcome"), false);
  assert.ok(textOf(tree).includes("What can I help with?"));

  // Type a prompt and submit.
  const composer = initialNodes.find(n => n.type === "ChatComposer");
  composer.props.onChange("Explain photosynthesis");
  tree = await view.render();
  const readyComposer = elements(tree).find(n => n.type === "ChatComposer");
  assert.equal(readyComposer.props.canSend, true);

  const sendPromise = readyComposer.props.onSubmit();
  await settle();

  assert.equal(view.calls.created.length, 1);
  assert.equal(view.calls.created[0].id, "thread-new");

  // Emit live SSE events: message_saved -> turn_started -> deltas -> sources -> title_updated -> turn_completed.
  emitEvent({ id: 1, event: "message_saved", data: { turn_id: "client-msg-1", thread: savedThread, message: userMsg } });
  emitEvent({
    id: 2,
    event: "turn_started",
    data: { turn_id: "client-msg-1", thread_id: "thread-new", agent_key: "mi", conversation_scope: "regular_chat", persona_mode: "neutral", auto_title: true },
  });
  emitEvent({ id: 3, event: "delta", data: { turn_id: "client-msg-1", delta: "Plants convert " } });
  emitEvent({ id: 4, event: "delta", data: { turn_id: "client-msg-1", delta: "**light**" } });
  tree = await view.render();

  const streamingArticle = elements(tree).find(n => n.type === "article" && n.props?.className?.includes?.("streaming"));
  assert.ok(streamingArticle, "renders live streaming assistant article");
  assert.equal(elements(streamingArticle).find(n => n.type === "Markdown").props.children, "Plants convert **light**");
  assert.equal(typeof elements(tree).find(n => n.type === "ChatComposer").props.onStop, "function", "Stop is wired while streaming");

  emitEvent({ id: 5, event: "title_updated", data: { turn_id: "client-msg-1", thread_id: "thread-new", title: "Photosynthesis basics" } });
  emitEvent({
    id: 6,
    event: "turn_completed",
    data: { turn: { id: "client-msg-1", status: "completed" }, thread: titledThread, message: assistantMsg },
  });
  resolveStream();
  await sendPromise;

  tree = await view.render();
  assert.ok(textOf(tree).includes("Photosynthesis basics"));
  const markdowns = elements(tree).filter(n => n.type === "Markdown");
  assert.deepEqual(markdowns.map(m => m.props.children), [
    "Explain photosynthesis",
    "Plants convert **light** into chemical energy.",
  ]);
  assert.equal(elements(tree).find(n => n.type === "ChatComposer").props.onStop, undefined);
});

test("existing ChatGPT-imported thread renders attachments, earlier pagination, inline rename, and delete confirmation", async () => {
  const importedThread = makeThread({
    id: "gpt-thread",
    title: "Imported travel log",
    external_source: "chatgpt",
    external_id: "conv-99",
    message_count: 3,
    version: 4,
  });
  const earlierMsg = makeMessage({ id: "m-0", thread_id: "gpt-thread", seq: 1, role: "user", content: "Earlier question" });
  const userMsg = makeMessage({
    id: "m-1",
    thread_id: "gpt-thread",
    seq: 2,
    role: "user",
    content: "Check these files",
    attachment_ids: ["a-img", "a-pdf", "a-missing"],
    attachments: [
      { id: "a-img", title: "Map", filename: "map.png", media_type: "image/png", size_bytes: 1200, is_image: true, content_url: "/api/agents/mi/assets/a-img/content", available: true },
      { id: "a-pdf", title: "Itinerary.pdf", filename: "itinerary.pdf", media_type: "application/pdf", size_bytes: 4000, is_image: false, content_url: "/api/agents/mi/assets/a-pdf/content", available: true },
      { id: "a-missing", title: "Old.txt", filename: "old.txt", media_type: "text/plain", size_bytes: 0, is_image: false, content_url: "/api/agents/mi/assets/a-missing/content", available: false },
    ],
  });
  const assistantMsg = makeMessage({ id: "m-2", thread_id: "gpt-thread", seq: 3, role: "assistant", content: "Looks great!" });

  const view = mountRegularChat(
    { threadId: "gpt-thread" },
    {
      getRegularChat: async (_key, _id, opts) => {
        if (opts?.before_seq === 2) {
          return {
            thread: importedThread,
            messages: [earlierMsg],
            total: 3,
            latest_seq: 3,
            has_more: false,
            next_after_seq: null,
            next_before_seq: null,
            active_turn: null,
          };
        }
        return {
          thread: importedThread,
          messages: [userMsg, assistantMsg],
          total: 3,
          latest_seq: 3,
          has_more: true,
          next_after_seq: null,
          next_before_seq: 2,
          active_turn: null,
        };
      },
      renameRegularChat: async (_key, _id, nextTitle) => ({
        ...importedThread,
        title: nextTitle,
        version: 5,
      }),
    },
  );

  let tree = await view.render();
  assert.ok(textOf(tree).includes("Imported travel log"));
  assert.ok(textOf(tree).includes("Imported from ChatGPT"));

  // Load earlier messages via pagination button.
  const earlierBtn = elements(tree).find(n => n.type === "button" && n.props?.className === "earlier");
  assert.equal(textOf(earlierBtn), "Show earlier messages");
  await earlierBtn.props.onClick();
  tree = await view.render();
  assert.deepEqual(
    elements(tree).filter(n => n.type === "Markdown").map(m => m.props.children),
    ["Earlier question", "Check these files", "Looks great!"],
  );

  // Inline rename from header pencil button.
  const renameBtn = elements(tree).find(n => n.type === "button" && n.props?.["aria-label"] === "Rename chat");
  renameBtn.props.onClick();
  tree = await view.render();
  const titleInput = elements(tree).find(n => n.type === "input" && n.props?.["aria-label"] === "Chat title");
  titleInput.props.onChange({ target: { value: "Japan travel log" } });
  tree = await view.render();
  const renameForm = elements(tree).find(n => n.type === "form" && n.props?.className === "regular-chat-rename-form");
  await renameForm.props.onSubmit({ preventDefault() {} });
  tree = await view.render();
  assert.ok(textOf(tree).includes("Japan travel log"));
  assert.equal(view.calls.api.some(c => c.fn === "renameRegularChat" && c.args[2] === "Japan travel log"), true);

  // Delete via ActionMenu opens ConfirmDialog and deletes thread on confirm.
  const menu = elements(tree).find(n => n.type === "ActionMenu");
  const deleteItem = menu.props.items.find(item => item.label === "Delete");
  deleteItem.onSelect();
  tree = await view.render();
  const dialog = elements(tree).find(n => n.type === "ConfirmDialog");
  assert.ok(dialog);
  assert.equal(dialog.props.title, 'Delete "Japan travel log"?');
  await dialog.props.onConfirm();
  assert.deepEqual(view.calls.deleted, ["gpt-thread"]);
});

test("opening a thread with an active turn subscribes to /events and Stop cancels the active turn", async () => {
  const activeThread = makeThread({ id: "t-live", title: "Live chat", version: 2, message_count: 1 });
  let onEvent = null;
  let finishSubscribe = null;

  const view = mountRegularChat(
    { threadId: "t-live" },
    {
      getRegularChat: async () => ({
        thread: activeThread,
        messages: [makeMessage({ id: "m-u", thread_id: "t-live", seq: 1, role: "user", content: "Write a poem" })],
        total: 1,
        latest_seq: 1,
        has_more: false,
        next_after_seq: null,
        next_before_seq: null,
        active_turn: {
          id: "m-u",
          agent_key: "mi",
          thread_id: "t-live",
          user_message_id: "m-u",
          conversation_scope: "regular_chat",
          persona_mode: "neutral",
          auto_title: false,
          status: "running",
          worker_id: null,
          assistant_content: "Roses are red",
          assistant_message_id: null,
          sources: [],
          title_suggestion: null,
          error: null,
          error_code: null,
          events_url: "/api/agents/mi/chats/t-live/events?turn_id=m-u",
          created_at: "2026-12-07T10:01:00Z",
          updated_at: "2026-12-07T10:01:02Z",
        },
      }),
      subscribeRegularChatEvents: async (_key, _tid, opts) => {
        onEvent = opts.onEvent;
        await new Promise(resolve => { finishSubscribe = resolve; });
      },
    },
  );

  await view.render();
  assert.equal(view.calls.api.some(c => c.fn === "subscribeRegularChatEvents"), true);

  // Replayed delta from event 0 must not duplicate active_turn.assistant_content.
  onEvent({ id: 3, event: "delta", data: { turn_id: "m-u", delta: "Roses are red" } });
  let tree = await view.render();
  const streamingArticle = elements(tree).find(n => n.type === "article" && n.props?.className?.includes?.("streaming"));
  assert.equal(elements(streamingArticle).find(n => n.type === "Markdown").props.children, "Roses are red");

  // Click Stop to cancel the active turn.
  const composer = elements(tree).find(n => n.type === "ChatComposer");
  await composer.props.onStop();
  finishSubscribe();
  tree = await view.render();
  assert.equal(view.calls.api.some(c => c.fn === "cancelRegularChatTurn" && c.args[2] === "m-u"), true);
  assert.ok(textOf(tree).includes("Reply stopped."));
});
