import assert from "node:assert/strict";
import { test } from "node:test";
import { createSiteBridge } from "./siteBridge.ts";
import { KADAN_SITE_BRIDGE_CHANNEL } from "./sites.ts";

function makeFakeHost(overrides = {}) {
  const posted = [];
  const frameWindow = {
    postMessage(message, targetOrigin) {
      posted.push({ message, targetOrigin });
    },
  };
  const winListeners = new Map();
  const docListeners = new Map();
  const windowTarget = {
    addEventListener(type, fn) {
      winListeners.set(type, fn);
    },
    removeEventListener(type, fn) {
      if (winListeners.get(type) === fn) winListeners.delete(type);
    },
  };
  const documentTarget = {
    visibilityState: "visible",
    addEventListener(type, fn) {
      docListeners.set(type, fn);
    },
    removeEventListener(type, fn) {
      if (docListeners.get(type) === fn) docListeners.delete(type);
    },
  };
  const timeouts = [];
  const intervals = [];
  let nextTimerId = 1;
  const setTimeoutFn = (cb, ms) => {
    const entry = { id: nextTimerId++, cb, ms, cleared: false };
    timeouts.push(entry);
    return entry.id;
  };
  const clearTimeoutFn = (id) => {
    const found = timeouts.find((t) => t.id === id);
    if (found) found.cleared = true;
  };
  const setIntervalFn = (cb, ms) => {
    const entry = { id: nextTimerId++, cb, ms, cleared: false };
    intervals.push(entry);
    return entry.id;
  };
  const clearIntervalFn = (id) => {
    const found = intervals.find((t) => t.id === id);
    if (found) found.cleared = true;
  };

  const eventSources = [];
  const eventSourceFactory = overrides.disableEventSource
    ? null
    : (url) => {
        const listeners = new Map();
        const es = {
          url,
          closed: false,
          onerror: null,
          addEventListener(type, fn) {
            listeners.set(type, fn);
          },
          emit(type, data) {
            listeners.get(type)?.({ data });
          },
          close() {
            this.closed = true;
          },
        };
        eventSources.push(es);
        return es;
      };

  return {
    posted,
    frameWindow,
    winListeners,
    docListeners,
    windowTarget,
    documentTarget,
    timeouts,
    intervals,
    setTimeoutFn,
    clearTimeoutFn,
    setIntervalFn,
    clearIntervalFn,
    eventSources,
    eventSourceFactory,
  };
}

test("postMessage bridge handles get, getAll, set, patch, delete, and subscribe strictly for active siteId", async () => {
  const host = makeFakeHost();
  const requests = [];
  const store = { count: 1 };
  let revision = 1;

  const fetchImpl = async (url, init = {}) => {
    requests.push({ url: String(url), method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : undefined });
    const path = String(url);
    if (path === "/kadan/api/sites/site-active/state" && init.method === "GET") {
      return {
        ok: true,
        status: 200,
        json: async () => ({ site_id: "site-active", revision, updated_at: "2026-12-07T19:00:00Z", values: { ...store } }),
      };
    }
    if (path === "/kadan/api/sites/site-active/state/count" && init.method === "GET") {
      return {
        ok: true,
        status: 200,
        json: async () => ({ site_id: "site-active", key: "count", value: store.count, revision }),
      };
    }
    if (path === "/kadan/api/sites/site-active/state/missing" && init.method === "GET") {
      return { ok: false, status: 404, json: async () => ({ detail: "Not found" }) };
    }
    if (path === "/kadan/api/sites/site-active/state/count" && init.method === "PUT") {
      store.count = JSON.parse(init.body).value;
      revision += 1;
      return {
        ok: true,
        status: 200,
        json: async () => ({ site_id: "site-active", key: "count", value: store.count, revision }),
      };
    }
    if (path === "/kadan/api/sites/site-active/state" && init.method === "PATCH") {
      Object.assign(store, JSON.parse(init.body).values);
      revision += 1;
      return {
        ok: true,
        status: 200,
        json: async () => ({ site_id: "site-active", revision, updated_at: "2026-12-07T19:01:00Z", values: { ...store } }),
      };
    }
    if (path === "/kadan/api/sites/site-active/state/temp" && init.method === "DELETE") {
      delete store.temp;
      revision += 1;
      return {
        ok: true,
        status: 200,
        json: async () => ({ site_id: "site-active", key: "temp", deleted: true, revision }),
      };
    }
    throw new Error(`Unexpected fetch ${init.method} ${path}`);
  };

  const bridge = createSiteBridge({
    siteId: "site-active",
    initialExpiresIn: 900,
    getFrameWindow: () => host.frameWindow,
    fetchImpl,
    eventSourceFactory: host.eventSourceFactory,
    windowTarget: host.windowTarget,
    documentTarget: host.documentTarget,
    setTimeoutFn: host.setTimeoutFn,
    clearTimeoutFn: host.clearTimeoutFn,
    setIntervalFn: host.setIntervalFn,
    clearIntervalFn: host.clearIntervalFn,
    refreshSession: async () => ({
      token: "kdn_site_refreshed",
      site_id: "site-active",
      slug: "habits",
      version_id: null,
      expires_at: "2026-12-07T20:00:00Z",
      expires_in: 900,
      content_url: "/kadan/api/sites/content/kdn_site_refreshed/habits/",
      shell_url: "/sites/habits/",
    }),
  });

  // Even if the iframe tries to inject another site_id, requests stay strictly bound to site-active.
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r1", op: "get", key: "count", site_id: "other-site" },
  });
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r2", op: "get", key: "missing" },
  });
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r3", op: "set", key: "count", value: 2 },
  });
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r4", op: "patch", partial: { temp: "yes" } },
  });
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r5", op: "delete", key: "temp" },
  });
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r6", op: "getAll" },
  });
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r7", op: "subscribe" },
  });

  const byId = (id) => host.posted.find((entry) => entry.message.kind === "response" && entry.message.id === id)?.message;
  assert.deepEqual(byId("r1"), { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "response", id: "r1", ok: true, result: 1, revision: 1 });
  assert.deepEqual(byId("r2"), { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "response", id: "r2", ok: true, result: null });
  assert.deepEqual(byId("r3"), { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "response", id: "r3", ok: true, result: 2, revision: 2 });
  assert.deepEqual(byId("r4"), {
    channel: KADAN_SITE_BRIDGE_CHANNEL,
    kind: "response",
    id: "r4",
    ok: true,
    result: { count: 2, temp: "yes" },
    revision: 3,
  });
  assert.deepEqual(byId("r5"), { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "response", id: "r5", ok: true, result: true, revision: 4 });
  assert.deepEqual(byId("r6"), {
    channel: KADAN_SITE_BRIDGE_CHANNEL,
    kind: "response",
    id: "r6",
    ok: true,
    result: { count: 2 },
    revision: 4,
  });
  assert.deepEqual(byId("r7"), {
    channel: KADAN_SITE_BRIDGE_CHANNEL,
    kind: "response",
    id: "r7",
    ok: true,
    result: { count: 2 },
    revision: 4,
  });

  // subscribe forces a state event push to the iframe
  const stateEvents = host.posted.filter((entry) => entry.message.kind === "event" && entry.message.event === "state");
  assert.ok(stateEvents.length >= 2);
  assert.deepEqual(stateEvents.at(-1).message.values, { count: 2 });
  assert.ok(requests.every((r) => r.url.startsWith("/kadan/api/sites/site-active/state")));
  assert.equal(host.eventSources.length, 1);
  assert.equal(host.eventSources[0].url, "/kadan/api/sites/site-active/state/events");

  bridge.destroy();
  assert.equal(host.eventSources[0].closed, true);
});

test("postMessage bridge rejects foreign windows, wrong channels, invalid payloads, and unsupported ops", async () => {
  const host = makeFakeHost();
  let fetchCalled = 0;
  const bridge = createSiteBridge({
    siteId: "site-1",
    initialExpiresIn: 900,
    getFrameWindow: () => host.frameWindow,
    fetchImpl: async () => {
      fetchCalled += 1;
      return { ok: true, status: 200, json: async () => ({}) };
    },
    eventSourceFactory: host.eventSourceFactory,
    windowTarget: host.windowTarget,
    documentTarget: host.documentTarget,
    setTimeoutFn: host.setTimeoutFn,
    clearTimeoutFn: host.clearTimeoutFn,
    setIntervalFn: host.setIntervalFn,
    clearIntervalFn: host.clearIntervalFn,
  });

  // Foreign window ignored completely
  await bridge.handleMessage({
    source: { postMessage() {} },
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "bad-src", op: "getAll" },
  });
  // Wrong channel ignored completely
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: "other:channel", kind: "request", id: "bad-ch", op: "getAll" },
  });
  assert.equal(host.posted.length, 0);
  assert.equal(fetchCalled, 0);

  // Invalid patch payload returns ok: false
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "bad-patch", op: "patch", partial: [1, 2] },
  });
  // Unsupported op returns ok: false
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "bad-op", op: "eval" },
  });

  assert.equal(host.posted.length, 2);
  assert.equal(host.posted[0].message.ok, false);
  assert.match(host.posted[0].message.error, /Invalid patch/);
  assert.equal(host.posted[1].message.ok, false);
  assert.match(host.posted[1].message.error, /Unsupported/);
  assert.equal(fetchCalled, 0);
  bridge.destroy();
});

test("SSE updates push new revisions, deduplicate identical revisions, and fall back to polling on error", async () => {
  const host = makeFakeHost();
  let polls = 0;
  const bridge = createSiteBridge({
    siteId: "site-live",
    initialExpiresIn: 900,
    getFrameWindow: () => host.frameWindow,
    fetchImpl: async () => {
      polls += 1;
      return {
        ok: true,
        status: 200,
        json: async () => ({ site_id: "site-live", revision: 9, updated_at: "2026-12-07T19:10:00Z", values: { score: 99 } }),
      };
    },
    eventSourceFactory: host.eventSourceFactory,
    windowTarget: host.windowTarget,
    documentTarget: host.documentTarget,
    setTimeoutFn: host.setTimeoutFn,
    clearTimeoutFn: host.clearTimeoutFn,
    setIntervalFn: host.setIntervalFn,
    clearIntervalFn: host.clearIntervalFn,
  });

  const es = host.eventSources[0];
  es.emit("state", JSON.stringify({ site_id: "site-live", revision: 5, updated_at: "2026-12-07T19:05:00Z", values: { score: 10 } }));
  es.emit("state", JSON.stringify({ site_id: "site-live", revision: 5, updated_at: "2026-12-07T19:05:00Z", values: { score: 10 } }));
  assert.equal(host.posted.length, 1);
  assert.deepEqual(host.posted[0].message.values, { score: 10 });

  // SSE error activates fallback polling
  es.onerror();
  assert.equal(host.intervals.length, 1);
  host.documentTarget.visibilityState = "hidden";
  host.intervals[0].cb();
  assert.equal(polls, 0, "hidden tabs skip polling");

  host.documentTarget.visibilityState = "visible";
  host.intervals[0].cb();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(polls, 1);
  assert.equal(host.posted.length, 2);
  assert.equal(host.posted[1].message.revision, 9);

  // Subsequent SSE event stops fallback polling
  es.emit("state", JSON.stringify({ site_id: "site-live", revision: 10, updated_at: null, values: { score: 100 } }));
  assert.equal(host.intervals[0].cleared, true);
  bridge.destroy();
});

test("bridge refreshes short-lived session tokens before expiry and reloads after wake if expired", async () => {
  const host = makeFakeHost();
  let currentTime = 1_000_000;
  const refreshCalls = [];
  const refreshedEvents = [];
  let authRequiredCount = 0;

  const bridge = createSiteBridge({
    siteId: "site-refresh",
    agentKey: "kadan",
    versionId: "ver-1",
    initialExpiresIn: 120,
    getFrameWindow: () => host.frameWindow,
    now: () => currentTime,
    onSessionRefreshed: (session, reload) => refreshedEvents.push({ token: session.token, reload }),
    onAuthRequired: () => {
      authRequiredCount += 1;
    },
    fetchImpl: async () => ({ ok: false, status: 401, json: async () => ({ detail: "Sign in" }) }),
    eventSourceFactory: host.eventSourceFactory,
    windowTarget: host.windowTarget,
    documentTarget: host.documentTarget,
    setTimeoutFn: host.setTimeoutFn,
    clearTimeoutFn: host.clearTimeoutFn,
    setIntervalFn: host.setIntervalFn,
    clearIntervalFn: host.clearIntervalFn,
    refreshSession: async (siteId, req, agentKey) => {
      refreshCalls.push({ siteId, req, agentKey });
      return {
        token: `kdn_site_${refreshCalls.length}`,
        site_id: siteId,
        slug: "habits",
        version_id: req?.version_id ?? null,
        expires_at: "2026-12-07T20:00:00Z",
        expires_in: 120,
        content_url: `/kadan/api/sites/content/kdn_site_${refreshCalls.length}/habits/`,
        shell_url: "/sites/habits/",
      };
    },
  });

  // Scheduled proactively at 75% of 120s = 90s
  assert.equal(host.timeouts.length, 1);
  assert.equal(host.timeouts[0].ms, 90_000);

  // Trigger proactive refresh before expiry -> reloadIfExpired is false
  currentTime += 90_000;
  await host.timeouts[0].cb();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(refreshCalls.length, 1);
  assert.deepEqual(refreshCalls[0], { siteId: "site-refresh", req: { version_id: "ver-1" }, agentKey: "kadan" });
  assert.deepEqual(refreshedEvents[0], { token: "kdn_site_1", reload: false });

  // Simulate device waking up after token expired -> visibilitychange triggers refresh with reload=true
  currentTime += 130_000;
  host.docListeners.get("visibilitychange")?.();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(refreshCalls.length, 2);
  assert.deepEqual(refreshedEvents[1], { token: "kdn_site_2", reload: true });

  // 401 on state fetch triggers onAuthRequired and responds with error
  await bridge.handleMessage({
    source: host.frameWindow,
    data: { channel: KADAN_SITE_BRIDGE_CHANNEL, kind: "request", id: "r-unauth", op: "getAll" },
  });
  assert.equal(authRequiredCount, 1);
  assert.equal(host.posted.at(-1).message.ok, false);

  bridge.destroy();
  assert.equal(host.winListeners.size, 0);
  assert.equal(host.docListeners.size, 0);
});
