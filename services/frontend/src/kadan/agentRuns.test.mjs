import assert from "node:assert/strict";
import { test } from "node:test";
import { activeRun, cancellableImage, currentResponseOutcome, imageStatus, isImageAsset, latestConversation, messageReceipt, readinessStatus, replyStatus, sleepStatus, CHAT_FIX_LABEL, CHAT_FIX_SECTION, visibleImageJobs } from "./agentRuns.ts";

test("failed responses are never shown as chat outcomes; stopped responses remain historical after newer work", () => {
  const conversation = { id: "chat", messages: [] };
  const failed = { id: "failed", conversation_id: "chat", status: "failed", error: "The agent requested multiple actions in a single step." };
  const stopped = { id: "stopped", conversation_id: "chat", status: "cancelled" };
  assert.equal(currentResponseOutcome(conversation, [failed]), undefined);
  assert.equal(currentResponseOutcome(conversation, [stopped]), stopped);
  for (const status of ["queued", "running", "completed"]) {
    assert.equal(currentResponseOutcome(conversation, [stopped, { ...stopped, id: "new", status }]), undefined);
  }
  assert.equal(currentResponseOutcome({ ...conversation, id: "another" }, [stopped]), undefined);
});

test("a later saved user message makes a prior stop historical before its run poll arrives", () => {
  const conversation = { id: "chat", messages: [{ id: "new", role: "user", created_at: "2026-10-30T12:00:00Z" }] };
  const stopped = { id: "stopped", conversation_id: "chat", status: "cancelled", trigger_message_id: "old", created_at: "2026-10-30T11:00:00Z" };
  assert.equal(currentResponseOutcome(conversation, [stopped]), undefined);
  assert.equal(currentResponseOutcome(conversation, [{ ...stopped, trigger_message_id: "new" }])?.id, "stopped");
});

test("only queued and running responses offer cancellation", () => {
  for (const status of ["queued", "running"]) assert.equal(activeRun({ status }), true);
  for (const status of ["completed", "failed", "cancelled"]) assert.equal(activeRun({ status }), false);
});

const text = (status) => status?.text ?? null;

test("reply status clears when work completes, fails or stops", () => {
  for (const status of ["completed", "failed", "cancelled"]) {
    assert.equal(replyStatus("Dot", [{ status }], { state: "ready", model_state: "loading" }), null);
  }
  assert.equal(replyStatus("Dot", [], { state: "model_required", download_state: "downloading" }), null);
});

test("queued work and a loading or downloading model read as getting ready", () => {
  const running = [{ status: "running" }];
  assert.equal(text(replyStatus("Dot", [{ status: "queued" }], undefined)), "Dot is getting ready…");
  assert.equal(text(replyStatus("Dot", [{ status: "queued" }], { state: "ready", model_state: "ready", inference_stage: "reading" })), "Dot is getting ready…");
  assert.equal(text(replyStatus("Dot", running, { state: "ready", model_state: "loading" })), "Dot is getting ready…");
  assert.equal(text(replyStatus("Dot", running, { state: "model_required", download_state: "downloading" })), "Dot is getting ready…");
  assert.equal(replyStatus("Dot", running, { state: "ready", model_state: "loading" }).tone, "busy");
});

test("a running reply reads as replying whatever stage the service reports", () => {
  const runs = [{ status: "completed" }, { status: "running" }];
  for (const hikari of [
    undefined,
    { state: "ready", model_state: "ready", inference_stage: "reading" },
    { state: "ready", model_state: "ready", inference_stage: "responding" },
    { state: "ready", model_state: "unloaded" },
    { state: "unavailable", model_state: "loading" },
    { state: "model_required", download_state: "failed" },
  ]) assert.equal(text(replyStatus("Dot", runs, hikari)), "Dot is replying…");
});

test("readiness says what is missing in plain words with a way forward, or that the agent is getting ready while it downloads", () => {
  const ready = { tsuchi: { state: "ready", message: "" }, hikari: { state: "ready", message: "" } };
  assert.equal(readinessStatus("Dot", null), null);
  assert.equal(readinessStatus("Dot", ready), null);

  const storage = readinessStatus("Dot", { ...ready, tsuchi: { state: "unavailable", message: "database locked" } });
  assert.equal(storage.text, "Dot can't reach its memories and chats right now.");
  assert.equal(storage.fix, "advanced");
  assert.equal(storage.detail, undefined);

  const model = (download_state) => readinessStatus("Dot", { ...ready, hikari: { state: "model_required", message: "No model", download_state } });
  assert.equal(model("downloading").text, "Dot can chat as soon as its download finishes. Notes you leave now are kept.");
  assert.equal(model("downloading").fix, "progress");
  for (const state of [undefined, null, "not_downloaded", "complete"]) {
    assert.equal(model(state).text, "Dot needs its chat AI model before it can reply.");
    assert.equal(model(state).fix, "set-up");
    assert.equal(model(state).detail, undefined);
  }
  for (const state of ["failed", "cancelled", "cancelling"]) {
    assert.equal(model(state).text, "The chat AI model didn't finish downloading, so Dot can't reply yet.");
    assert.equal(model(state).fix, "finish-setup");
  }

  const offline = readinessStatus("Dot", { ...ready, hikari: { state: "unavailable", message: "worker crashed" } });
  assert.equal(offline.text, "Dot can't reply because its AI models aren't running.");
  assert.equal(offline.fix, "ai-models");
  assert.equal(offline.detail, undefined);
  for (const status of [storage, model(undefined), offline]) assert.equal(CHAT_FIX_LABEL[status.fix].length > 0, true);
  assert.deepEqual(CHAT_FIX_LABEL, { progress: "See progress", "set-up": "Set up chat", "finish-setup": "Finish setup", "ai-models": "Open AI models", advanced: "Open Advanced" });
  assert.deepEqual(CHAT_FIX_SECTION, { progress: "ai-models", "set-up": "ai-models", "finish-setup": "ai-models", "ai-models": "ai-models", advanced: "advanced" });
});

test("message receipt transitions cleanly without cold-start flicker, offline false reads, or failed-run false reads", () => {
  const outgoing = { id: "u1", role: "user" };
  const saved = { id: "u1", role: "user" };
  const readyLocal = { state: "ready", model_id: "inkling-2-mini-iq4-nl", model_state: "ready" };
  const readAt = "2026-10-23T10:00:01Z";

  assert.equal(messageReceipt("chat", [], -1, null, [], readyLocal), null);
  assert.equal(messageReceipt("chat", [outgoing], 0, outgoing, [], readyLocal, false), "Sending…");
  assert.equal(messageReceipt("chat", [saved], 0, null, [], readyLocal, false), null);
  assert.equal(messageReceipt("chat", [saved], 0, null, [], readyLocal, true), "Delivered");
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "queued" }], readyLocal),
    "Delivered",
  );
  // Running in prepare() before Hikari accepts the stream (read_at unset) stays Delivered.
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "running", read_at: null }], readyLocal),
    "Delivered",
  );
  // Cold-start unloaded/loading/downloading/error/unavailable/unknown states never mark Read.
  for (const hikari of [
    undefined,
    { state: "ready", model_id: null, model_state: null },
    { state: "ready", model_id: "inkling-2-mini-iq4-nl", model_state: null },
    { state: "ready", model_id: "inkling-2-mini-iq4-nl", model_state: "unloaded" },
    { state: "ready", model_id: "inkling-2-mini-iq4-nl", model_state: "loading" },
    { state: "ready", model_id: "inkling-2-mini-iq4-nl", model_state: "offloaded" },
    { state: "ready", model_id: "inkling-2-mini-iq4-nl", model_state: "error" },
    { state: "model_required", model_id: "inkling-2-mini-iq4-nl", download_state: "downloading" },
    { state: "model_required", model_id: "inkling-2-mini-iq4-nl", download_state: "not_downloaded" },
    { state: "unavailable", model_id: null },
  ]) {
    assert.equal(
      messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "running", read_at: readAt }], hikari),
      "Delivered",
    );
  }
  // Ready local model marks Read once the stream opens (read_at set).
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "running", read_at: readAt }], readyLocal),
    "Read",
  );
  // Clean completions (including historical runs without read_at) are Read.
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "completed", error: null }], readyLocal),
    "Read",
  );
  // 1-on-1 failure recovery completes with error != null and must stay Delivered.
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "completed", error: "Hikari offline" }], readyLocal),
    "Delivered",
  );
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "cancelled", error: null }], readyLocal),
    "Delivered",
  );
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "u1", status: "failed", error: "Failed" }], readyLocal),
    "Delivered",
  );
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "other", trigger_message_id: "u1", status: "completed", error: null }], readyLocal),
    "Delivered",
  );
  assert.equal(
    messageReceipt("chat", [saved], 0, null, [{ conversation_id: "chat", trigger_message_id: "older", status: "completed", error: null }], readyLocal),
    "Delivered",
  );
});

test("a completed image stays pending delivery until its message is saved", () => {
  assert.equal(text(imageStatus({ status: "completed", delivered_message_id: null })), "Adding your picture to the chat…");
  assert.equal(imageStatus({ status: "completed", delivered_message_id: "message" }), null);
});

test("image failure and cancellation remain visible without offering another cancellation", () => {
  const failed = imageStatus({ status: "failed", error: "Worker unavailable" });
  assert.equal(failed.text, "Couldn't make your picture.");
  assert.equal(failed.detail, "Worker unavailable");
  assert.equal(text(imageStatus({ status: "cancelling" })), "Stopping your picture…");
  assert.equal(text(imageStatus({ status: "cancelled" })), "Picture stopped.");
  for (const status of ["queued", "running"]) assert.equal(text(imageStatus({ status })), "Making your picture…");
  for (const status of ["cancelling", "cancelled", "failed", "completed"]) {
    assert.equal(cancellableImage({ status }), false);
  }
  for (const status of ["queued", "running"]) assert.equal(cancellableImage({ status }), true);
});

test("failed and cancelled image notices clear once newer image work starts or a later user message is sent", () => {
  const baseChat = {
    id: "chat",
    messages: [{ id: "u1", role: "user", created_at: "2026-11-28T13:15:10Z" }],
  };
  const failed = {
    id: "job-1",
    conversation_id: "chat",
    status: "failed",
    error: "unsupported_dtype",
    delivered_message_id: null,
    created_at: "2026-11-28T13:15:21Z",
    updated_at: "2026-11-28T13:15:22Z",
  };
  const cancelled = {
    id: "job-c",
    conversation_id: "chat",
    status: "cancelled",
    error: null,
    delivered_message_id: null,
    created_at: "2026-11-28T13:15:21Z",
    updated_at: "2026-11-28T13:15:25Z",
  };
  const otherChatJob = { ...failed, id: "other", conversation_id: "other-chat" };

  // Current failure/cancellation stays visible before newer work.
  assert.deepEqual(visibleImageJobs(baseChat, [failed, otherChatJob]).map((j) => j.id), ["job-1"]);
  assert.deepEqual(visibleImageJobs(baseChat, [cancelled]).map((j) => j.id), ["job-c"]);

  // Cleared as soon as a newer image job is queued, running, or completed/delivered.
  for (const nextStatus of ["queued", "running", "completed"]) {
    const newer = {
      id: "job-2",
      conversation_id: "chat",
      status: nextStatus,
      error: null,
      delivered_message_id: nextStatus === "completed" ? "msg-2" : null,
      created_at: "2026-11-28T14:40:00Z",
      updated_at: "2026-11-28T14:40:10Z",
    };
    const expected = nextStatus === "completed" ? [] : ["job-2"];
    assert.deepEqual(visibleImageJobs(baseChat, [failed, newer]).map((j) => j.id), expected);
    assert.deepEqual(visibleImageJobs(baseChat, [cancelled, newer]).map((j) => j.id), expected);
  }

  // Cleared once the user sends a later message after the failure/cancellation.
  const laterChat = {
    id: "chat",
    messages: [
      ...baseChat.messages,
      { id: "u2", role: "user", created_at: "2026-11-28T14:00:00Z" },
    ],
  };
  assert.deepEqual(visibleImageJobs(laterChat, [failed]), []);
  assert.deepEqual(visibleImageJobs(laterChat, [cancelled]), []);

  // A job that fails AFTER an earlier follow-up user message stays visible.
  const lateFailure = { ...failed, updated_at: "2026-11-28T14:05:00Z" };
  assert.deepEqual(visibleImageJobs(laterChat, [lateFailure]).map((j) => j.id), ["job-1"]);

  // Active and undelivered jobs stay visible even alongside newer user messages.
  const active = { ...failed, id: "job-active", status: "running", error: null };
  const undelivered = { ...failed, id: "job-ready", status: "completed", error: null, delivered_message_id: null };
  assert.deepEqual(
    visibleImageJobs(laterChat, [active, undelivered]).map((j) => j.id),
    ["job-active", "job-ready"],
  );
});

test("attachments need both image metadata fields before rendering inline", () => {
  assert.equal(isImageAsset({ is_image: true, media_type: "image/png" }), true);
  assert.equal(isImageAsset({ is_image: false, media_type: "image/png" }), false);
  assert.equal(isImageAsset({ is_image: true, media_type: "text/html" }), false);
});

test("late and duplicate polls cannot replace newer confirmed messages", () => {
  const saved = { id: "conversation", version: 4, messages: [{ id: "latest" }] };
  assert.equal(latestConversation(saved, { ...saved, version: 3, messages: [] }), saved);
  assert.equal(latestConversation(saved, { ...saved }), saved);
  assert.equal(latestConversation(saved, { ...saved, id: "other", version: 8 }), saved);
  const next = { ...saved, version: 5, messages: [...saved.messages, { id: "image" }] };
  assert.equal(latestConversation(saved, next), next);
});

test("sleeping banner replaces queued reply status until wake-up while letting active replies show", () => {
  assert.equal(sleepStatus("Dot", "awake", "7:00 AM"), null);
  assert.equal(sleepStatus("Dot", "drowsy", "7:00 AM"), null);
  const banner = sleepStatus("Dot", "sleeping", "7:00 AM");
  assert.deepEqual(banner, {
    text: "Dot is sleeping until 7:00 AM — messages will be read when they wake up. Scheduled routines still run.",
    tone: "sleep",
  });
  assert.equal(
    sleepStatus("Dot", "sleeping", null).text,
    "Dot is sleeping — messages will be read when they wake up. Scheduled routines still run.",
  );
  // Queued overnight messages defer to the sleeping banner instead of showing "getting ready…".
  assert.equal(replyStatus("Dot", [{ status: "queued" }], undefined, "sleeping"), null);
  // A run that is actively running still reports replying.
  assert.equal(text(replyStatus("Dot", [{ status: "running" }], undefined, "sleeping")), "Dot is replying…");
});

test("a downloading chat model carries its real progress into the chat status", () => {
  const status = readinessStatus("Dot", {
    tsuchi: { state: "ready", message: "" },
    hikari: { state: "model_required", message: "", model_id: "m", download_state: "downloading", downloaded_bytes: 42, total_bytes: 100 },
  });
  assert.deepEqual(JSON.parse(JSON.stringify(status.progress)), { done: 42, total: 100 });
});
