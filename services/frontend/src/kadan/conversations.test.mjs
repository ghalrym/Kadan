import assert from "node:assert/strict";
import { test } from "node:test";
import { pickConversation } from "./conversations.ts";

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
