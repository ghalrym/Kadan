import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const plain = value => JSON.parse(JSON.stringify(value));

class FakeApiError extends Error {
  constructor(message, status, code) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

const regularChatSource = ts.transpileModule(
  readFileSync(new URL("./regularChat.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } },
).outputText;

function loadRegularChat({ apiCalls = [], apiResult = () => null, fetchImpl = null, targetPrefix = "/kadan/api" } = {}) {
  const source = regularChatSource;
  const exports = {};
  const dispatched = [];
  const context = {
    exports,
    URLSearchParams,
    TextDecoder,
    TextEncoder,
    AbortController,
    window: {
      dispatchEvent(event) {
        dispatched.push(event);
      },
    },
    CustomEvent: class CustomEvent {
      constructor(type, init) {
        this.type = type;
        this.detail = init?.detail;
      }
    },
    fetch: fetchImpl ?? (async () => { throw new Error("Unexpected fetch"); }),
    require(name) {
      if (name === "./api") {
        return {
          agentPath: key => `/agents/${encodeURIComponent(key)}`,
          resolveKadanApiUrl: path => `${targetPrefix}${path}`,
          ApiError: FakeApiError,
          api: async (path, body, method) => {
            apiCalls.push({ path, body, method });
            return apiResult(path, body, method);
          },
        };
      }
      throw new Error(`Unexpected import ${name}`);
    },
  };
  runInNewContext(source, context);
  return { mod: exports, dispatched };
}

function makeThread(overrides = {}) {
  return {
    id: "t-1",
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
    id: "m-1",
    thread_id: "t-1",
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

test("parseSseChunk incrementally parses SSE frames across chunk boundaries, skips keepalives, and ignores malformed JSON", () => {
  const { mod } = loadRegularChat();
  const chunk1 =
    ": keepalive\r\n\r\n" +
    'id: 1\r\nevent: turn_started\r\ndata: {"turn_id":"turn-1","thread_id":"t-1","agent_key":"mi","conversation_scope":"regular_chat","persona_mode":"neutral","auto_title":true}\r\n\r\n' +
    'id: 2\nevent: delta\ndata: {"turn_id":"turn-1","del';
  const first = mod.parseSseChunk(chunk1);
  assert.equal(first.frames.length, 1);
  assert.equal(first.frames[0].id, 1);
  assert.equal(first.frames[0].event, "turn_started");
  assert.equal(first.frames[0].data.turn_id, "turn-1");
  assert.ok(first.remainder.includes('id: 2'));

  const chunk2 =
    first.remainder +
    'ta":"Hello "}\n\n' +
    "id: 3\nevent: delta\ndata: not-valid-json\n\n" +
    'id: 4\nevent: delta\ndata: {"turn_id":"turn-1","delta":"world!"}\n\n';
  const second = mod.parseSseChunk(chunk2);
  assert.equal(second.remainder, "");
  assert.equal(second.frames.length, 2);
  assert.deepEqual(plain(second.frames.map(f => f.data.delta)), ["Hello ", "world!"]);
});

test("applyRegularChatEvent transitions through full streaming turn lifecycle, failure, and cancellation", () => {
  const { mod } = loadRegularChat();
  const thread1 = makeThread({ version: 1 });
  const thread2 = makeThread({ version: 2, message_count: 1, last_message_at: "2026-12-07T10:01:00Z" });
  const thread3 = makeThread({ version: 3, title: "Greeting chat", message_count: 2, last_message_at: "2026-12-07T10:01:05Z" });
  const userMsg = makeMessage({ id: "m-user", seq: 1, role: "user", content: "Hi!" });
  const assistantMsg = makeMessage({
    id: "m-asst",
    seq: 2,
    role: "assistant",
    content: "Hello there!",
    sources: [{ label: "Docs", url: "https://example.com/docs" }],
  });

  let state = mod.createInitialStreamState(null);
  assert.equal(state.turnStatus, "idle");

  state = mod.applyRegularChatEvent(state, {
    id: 1,
    event: "message_saved",
    data: { turn_id: "m-user", thread: thread2, message: userMsg },
  });
  assert.equal(state.turnStatus, "queued");
  assert.equal(state.activeTurnId, "m-user");
  assert.equal(state.messages.length, 1);

  state = mod.applyRegularChatEvent(state, {
    id: 2,
    event: "turn_started",
    data: {
      turn_id: "m-user",
      thread_id: "t-1",
      agent_key: "mi",
      conversation_scope: "regular_chat",
      persona_mode: "neutral",
      auto_title: true,
    },
  });
  assert.equal(state.turnStatus, "running");

  state = mod.applyRegularChatEvent(state, {
    id: 3,
    event: "delta",
    data: { turn_id: "m-user", delta: "Hello " },
  });
  state = mod.applyRegularChatEvent(state, {
    id: 4,
    event: "delta",
    data: { turn_id: "m-user", delta: "there!" },
  });
  assert.equal(state.streamingContent, "Hello there!");

  state = mod.applyRegularChatEvent(state, {
    id: 5,
    event: "sources",
    data: { turn_id: "m-user", sources: [{ label: "Docs", url: "https://example.com/docs" }] },
  });
  assert.equal(state.streamingSources.length, 1);

  state = mod.applyRegularChatEvent(state, {
    id: 6,
    event: "title_updated",
    data: { turn_id: "m-user", thread_id: "t-1", title: "Greeting chat" },
  });
  assert.equal(state.thread.title, "Greeting chat");

  state = mod.applyRegularChatEvent(state, {
    id: 7,
    event: "turn_completed",
    data: {
      turn: { id: "m-user", status: "completed" },
      thread: thread3,
      message: assistantMsg,
    },
  });
  assert.equal(state.turnStatus, "completed");
  assert.equal(state.activeTurnId, null);
  assert.equal(state.streamingContent, "");
  assert.equal(state.streamingSources.length, 0);
  assert.deepEqual(plain(state.messages.map(m => m.id)), ["m-user", "m-asst"]);
  assert.equal(state.lastEventId, 7);

  // Failure path
  const failed = mod.applyRegularChatEvent(
    { ...mod.createInitialStreamState(null), thread: thread1, activeTurnId: "t-fail", turnStatus: "running", streamingContent: "partial" },
    { id: 2, event: "turn_failed", data: { turn_id: "t-fail", error: "Model busy", code: "model_busy" } },
  );
  assert.equal(failed.turnStatus, "failed");
  assert.equal(failed.activeTurnId, null);
  assert.equal(failed.streamingContent, "");
  assert.equal(failed.turnError, "Model busy");
  assert.equal(failed.turnErrorCode, "model_busy");

  // Cancellation path
  const cancelled = mod.applyRegularChatEvent(
    { ...mod.createInitialStreamState(null), thread: thread1, activeTurnId: "t-cancel", turnStatus: "running", streamingContent: "partial" },
    { id: 3, event: "turn_cancelled", data: { turn_id: "t-cancel" } },
  );
  assert.equal(cancelled.turnStatus, "cancelled");
  assert.equal(cancelled.activeTurnId, null);
  assert.equal(cancelled.streamingContent, "");
});

test("list sorting, upsert, remove, pagination append, and URL resolution behave predictably", () => {
  const { mod } = loadRegularChat({ targetPrefix: "/kadan/api/network/agents/m1/relay/kadan/api" });
  const a = makeThread({ id: "a", updated_at: "2026-12-01T10:00:00Z", last_message_at: "2026-12-06T10:00:00Z" });
  const b = makeThread({ id: "b", updated_at: "2026-12-05T10:00:00Z", last_message_at: null });
  const c = makeThread({ id: "c", updated_at: "2026-12-07T10:00:00Z", last_message_at: "2026-12-07T10:00:00Z" });

  assert.deepEqual(plain(mod.sortRegularChatsDesc([b, a, c]).map(t => t.id)), ["c", "a", "b"]);

  const upserted = mod.upsertRegularChat([c, a], { ...b, title: "Updated", last_message_at: "2026-12-08T00:00:00Z" });
  assert.deepEqual(plain(upserted.map(t => t.id)), ["b", "c", "a"]);

  assert.deepEqual(plain(mod.removeRegularChat(upserted, "c").map(t => t.id)), ["b", "a"]);

  const appended = mod.appendRegularChatsPage(
    { items: [c, a], total: 3, hasMore: true, nextCursor: "cur-1" },
    { items: [a, b], total: 3, has_more: false, next_cursor: null },
  );
  assert.deepEqual(plain(appended.items.map(t => t.id)), ["c", "a", "b"]);
  assert.equal(appended.hasMore, false);
  assert.equal(appended.nextCursor, null);

  // URL resolution strips leading /api before delegating to resolveKadanApiUrl.
  assert.equal(
    mod.resolveRegularChatUrl("/api/agents/mi/assets/a1/content"),
    "/kadan/api/network/agents/m1/relay/kadan/api/agents/mi/assets/a1/content",
  );
  assert.equal(
    mod.resolveRegularChatUrl("/kadan/api/agents/mi/assets/a1/content"),
    "/kadan/api/agents/mi/assets/a1/content",
  );
  assert.equal(mod.resolveRegularChatUrl("https://example.com/file.png"), "https://example.com/file.png");
  assert.equal(mod.formatThreadSourceLabel("chatgpt"), "ChatGPT");
  assert.equal(mod.formatThreadSourceLabel(null), null);
});

test("regularChatReadinessStatus returns neutral plain-language states without persona copy", () => {
  const { mod } = loadRegularChat();
  assert.equal(mod.regularChatReadinessStatus(null), null);
  assert.equal(
    mod.regularChatReadinessStatus({
      tsuchi: { state: "ready", message: "ok" },
      hikari: { state: "ready", message: "ok", model_id: "inkling-2-mini-iq4-nl" },
    }),
    null,
  );

  const downloading = mod.regularChatReadinessStatus({
    tsuchi: { state: "ready", message: "ok" },
    hikari: {
      state: "model_required",
      message: "Downloading",
      model_id: null,
      download_state: "downloading",
      downloaded_bytes: 500,
      total_bytes: 1000,
    },
  });
  assert.equal(downloading.tone, "busy");
  assert.equal(downloading.fix, "progress");
  assert.deepEqual(plain(downloading.progress), { done: 500, total: 1000 });

  const needsModel = mod.regularChatReadinessStatus({
    tsuchi: { state: "ready", message: "ok" },
    hikari: { state: "model_required", message: "Missing", model_id: null, download_state: "not_downloaded" },
  });
  assert.equal(needsModel.fix, "set-up");
  assert.equal(needsModel.text, "Download an AI model to start chatting.");

  const storageDown = mod.regularChatReadinessStatus({
    tsuchi: { state: "unavailable", message: "db error" },
    hikari: { state: "ready", message: "ok", model_id: "inkling" },
  });
  assert.equal(storageDown.fix, "advanced");
});

test("HTTP helpers call expected Regular Chat endpoints and SSE helpers stream events and surface 401 auth", async () => {
  const apiCalls = [];
  const fetchCalls = [];
  const encoder = new TextEncoder();

  const makeStreamResponse = (chunks, status = 200) => ({
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? "OK" : "Unauthorized",
    body: {
      getReader() {
        let index = 0;
        return {
          async read() {
            if (index >= chunks.length) return { done: true, value: undefined };
            return { done: false, value: encoder.encode(chunks[index++]) };
          },
          releaseLock() {},
        };
      },
    },
    async json() {
      return { detail: "Sign in required", code: "auth_required" };
    },
  });

  let nextFetchResponse = makeStreamResponse([
    'id: 1\nevent: delta\ndata: {"turn_id":"turn-1","delta":"Hi"}\n\n',
    'id: 2\nevent: turn_cancelled\ndata: {"turn_id":"turn-1"}\n\n',
  ]);

  const { mod, dispatched } = loadRegularChat({
    apiCalls,
    fetchImpl: async (url, init) => {
      fetchCalls.push({ url, init });
      return nextFetchResponse;
    },
  });

  await mod.listRegularChats("mi", { q: "budget", limit: 30, cursor: "next-1" });
  await mod.createRegularChat("mi", { title: "Budget 2027" });
  await mod.getRegularChat("mi", "t-1", { before_seq: 50, limit: 100 });
  await mod.renameRegularChat("mi", "t-1", "New Title", 2);
  await mod.deleteRegularChat("mi", "t-1", 3);
  await mod.cancelRegularChatTurn("mi", "t-1", "turn-9");

  assert.equal(apiCalls[0].path, "/agents/mi/chats?q=budget&limit=30&cursor=next-1");
  assert.equal(apiCalls[1].path, "/agents/mi/chats");
  assert.deepEqual(plain(apiCalls[1].body), { title: "Budget 2027" });
  assert.equal(apiCalls[1].method, "POST");
  assert.equal(apiCalls[2].path, "/agents/mi/chats/t-1?before_seq=50&limit=100");
  assert.equal(apiCalls[3].path, "/agents/mi/chats/t-1");
  assert.deepEqual(plain(apiCalls[3].body), { title: "New Title", expected_version: 2 });
  assert.equal(apiCalls[3].method, "PATCH");
  assert.equal(apiCalls[4].path, "/agents/mi/chats/t-1?expected_version=3");
  assert.equal(apiCalls[4].method, "DELETE");
  assert.equal(apiCalls[5].path, "/agents/mi/chats/t-1/turns/turn-9/cancel");
  assert.equal(apiCalls[5].method, "POST");

  const received = [];
  await mod.streamRegularChatMessage(
    "mi",
    "t-1",
    { message_id: "m-1", content: "Hello", attachment_ids: ["a-1"], expected_version: 1 },
    { onEvent: ev => received.push(ev) },
  );
  assert.equal(fetchCalls[0].url, "/kadan/api/agents/mi/chats/t-1/messages/stream");
  assert.equal(fetchCalls[0].init.method, "POST");
  assert.deepEqual(plain(received.map(e => e.event)), ["delta", "turn_cancelled"]);

  nextFetchResponse = makeStreamResponse([], 401);
  await assert.rejects(
    () => mod.subscribeRegularChatEvents("mi", "t-1", { turnId: "turn-1", afterEventId: 2, onEvent() {} }),
    err => err.status === 401 && err.code === "auth_required",
  );
  assert.equal(fetchCalls[1].url, "/kadan/api/agents/mi/chats/t-1/events?turn_id=turn-1&after_event_id=2");
  assert.equal(fetchCalls[1].init.headers["Last-Event-ID"], "2");
  assert.equal(dispatched.some(ev => ev.type === "kadan:auth-required"), true);
});
