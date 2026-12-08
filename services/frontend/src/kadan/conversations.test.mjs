import assert from "node:assert/strict";
import { test } from "node:test";
import { pickConversation, relativeTime } from "./conversations.ts";

const row = (id, updated_at, extra = {}) => ({
  id, agent_key: "guide", title: id, message_count: 1, preview: "",
  version: 1, created_at: updated_at, updated_at, ...extra,
});

test("opens the preferred chat while it exists, otherwise the latest", () => {
  const rows = [row("old", "2026-01-01T00:00:00Z"), row("recent", "2026-01-02T00:00:00Z")];
  assert.equal(pickConversation(rows, "old"), "old");
  assert.equal(pickConversation(rows, "gone"), "recent");
  assert.equal(pickConversation([], null), null);
});

test("relative times stay compact", () => {
  const now = Date.parse("2026-03-10T12:00:00Z");
  assert.equal(relativeTime("2026-03-10T11:59:30Z", now), "now");
  assert.equal(relativeTime("2026-03-10T11:55:00Z", now), "5m");
  assert.equal(relativeTime("2026-03-10T09:00:00Z", now), "3h");
  assert.equal(relativeTime("2026-03-08T12:00:00Z", now), "2d");
});
