import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

function loadDreaming(apiCalls = []) {
  const source = ts.transpileModule(
    readFileSync(new URL("./dreaming.ts", import.meta.url), "utf8"),
    { compilerOptions: { module: ts.ModuleKind.CommonJS } },
  ).outputText;
  const exports = {};
  const modules = {
    "./api": {
      agentPath: (key) => `/agents/${encodeURIComponent(key)}`,
      async api(path, body, method) {
        apiCalls.push({ path, body, method });
        return { ok: true };
      },
    },
  };
  runInNewContext(source, {
    exports,
    URLSearchParams,
    require: (name) => {
      assert.ok(name in modules, `Unexpected require(${name})`);
      return modules[name];
    },
  });
  return exports;
}

const dreaming = loadDreaming();

test("validateSleepSchedule checks valid 24-hour times and rejects identical bedtime and wake time", () => {
  assert.equal(dreaming.validateSleepSchedule("23:00", "07:00"), null);
  assert.equal(dreaming.validateSleepSchedule("00:30", "08:15"), null);
  assert.equal(dreaming.validateSleepSchedule("23:00", "23:00"), "Bedtime and wake time must be different.");
  assert.equal(dreaming.validateSleepSchedule("99:00", "07:00"), "Choose a valid bedtime.");
  assert.equal(dreaming.validateSleepSchedule("23:00", "bad"), "Choose a valid wake time.");
});

test("formatClock24To12 formats 24-hour strings into friendly local times", () => {
  assert.equal(dreaming.formatClock24To12("23:00"), "11:00 PM");
  assert.equal(dreaming.formatClock24To12("07:00"), "7:00 AM");
  assert.equal(dreaming.formatClock24To12("00:15"), "12:15 AM");
  assert.equal(dreaming.formatClock24To12("12:30"), "12:30 PM");
  assert.equal(dreaming.formatClock24To12("invalid"), "invalid");
});

test("sleeping banner and presence helpers use plain, jargon-free language", () => {
  assert.equal(
    dreaming.sleepingBannerText("Mi", "7:00 AM"),
    "Mi is sleeping until 7:00 AM — messages will be read when they wake up. Scheduled routines still run.",
  );
  assert.equal(
    dreaming.sleepingBannerText("Mi", null),
    "Mi is sleeping — messages will be read when they wake up. Scheduled routines still run.",
  );
  assert.equal(dreaming.sleepPresenceLabel("awake"), null);
  assert.equal(dreaming.sleepPresenceLabel("drowsy"), "Getting sleepy");
  assert.equal(dreaming.sleepPresenceLabel("sleeping", "7:00 AM", null), "Sleeping until 7:00 AM");
  assert.equal(
    dreaming.sleepPresenceLabel("sleeping", "7:00 AM", "web_research"),
    "Sleeping until 7:00 AM · Reading the web",
  );
});

test("pet state mapping and wake transitions handle sleep phases and stages", () => {
  assert.equal(dreaming.sleepPetStateFromSnapshot("awake"), null);
  assert.equal(dreaming.sleepPetStateFromSnapshot("drowsy"), "drowsy");
  assert.equal(dreaming.sleepPetStateFromSnapshot("sleeping", null), "sleeping");
  assert.equal(dreaming.sleepPetStateFromSnapshot("sleeping", "day_review"), "dreaming");
  assert.equal(dreaming.sleepPetStateFromSnapshot("sleeping", "memory_consolidation"), "writing");
  assert.equal(dreaming.sleepPetStateFromSnapshot("sleeping", "web_research"), "reading");
  assert.equal(dreaming.sleepPetStateFromSnapshot("sleeping", "dataset_curation"), "dreaming");
  assert.equal(dreaming.sleepPetStateFromSnapshot("sleeping", "adapter_training"), "dreaming");
  assert.equal(dreaming.sleepPetStateFromSnapshot("sleeping", "rollout_gate"), "dreaming");
  assert.equal(dreaming.dreamStageLabel("adapter_training"), "Learning overnight");
  assert.equal(dreaming.dreamStageLabel("rollout_gate"), "Checking overnight updates");

  assert.equal(dreaming.wakeReactionForTransition("sleeping", "awake", false), "stretching");
  assert.equal(dreaming.wakeReactionForTransition("sleeping", "awake", true), "startled");
  assert.equal(dreaming.wakeReactionForTransition("drowsy", "awake", false), null);
  assert.equal(dreaming.wakeReactionForTransition("sleeping", "sleeping", false), null);
});

test("journal helpers parse highlights and format skip reasons cleanly", () => {
  const parsed = dreaming.parseDreamHighlights({
    chat_reflections: 3,
    work_takeaways: 2,
    memories_tidied: 5,
    topics_read: ["Rust async traits", "  ", "SQLite WAL"],
    dataset_counts: { cognitive: 2, chat: 1, harness: 3 },
    notices: ["Overnight web reading was skipped."],
  });
  assert.equal(
    JSON.stringify(parsed),
    JSON.stringify({
      chatReflections: 3,
      workTakeaways: 2,
      memoriesTidied: 5,
      topicsRead: ["Rust async traits", "SQLite WAL"],
      notices: ["Overnight web reading was skipped."],
      savedExamples: 6,
      deepDreamingBadge: null,
    }),
  );

  const promoted = dreaming.parseDreamHighlights({
    deep_dreaming: { promoted_domain: "cognitive" },
  });
  assert.equal(
    JSON.stringify(promoted.deepDreamingBadge),
    JSON.stringify({ text: "Deep Dreaming updated Thinking & learning", tone: "ok" }),
  );
  const skipped = dreaming.parseDreamHighlights({
    deep_dreaming: { discarded_domain: "chat" },
  });
  assert.equal(
    JSON.stringify(skipped.deepDreamingBadge),
    JSON.stringify({ text: "Deep Dreaming skipped an update to protect quality", tone: "muted" }),
  );
  assert.equal(
    dreaming.dreamSkipReasonText("offline"),
    "Skipped because this computer was offline or asleep during bedtime.",
  );
  assert.equal(dreaming.dreamSkipReasonText("wake_early"), "Woke up early at your request.");
  assert.equal(dreaming.dreamRunStatusLabel("completed"), "Finished");
  assert.equal(dreaming.dreamRunStatusLabel("interrupted"), "Woke up early");
  assert.equal(dreaming.dreamRunStatusTone("completed"), "ok");
  assert.equal(dreaming.dreamRunStatusTone("running"), "busy");
});

test("Dreaming API client targets Kadan owner-authenticated dreaming routes", async () => {
  const calls = [];
  const client = loadDreaming(calls);
  await client.getDreamingSettings("mi");
  await client.updateDreamingSettings("mi", { enabled: true, sleep_time: "23:00", wake_time: "07:00", expected_version: 2 });
  await client.getDreamingStatus("mi");
  await client.wakeAgentEarly("mi");
  await client.listDreamJournal("mi", { limit: 10, cursor: "abc" });
  await client.getDreamJournalEntry("mi", "run-1");
  await client.rollbackDreamingDomain("mi", "cognitive");
  await client.resetDreamingHabits("mi", "all");

  assert.equal(
    JSON.stringify(calls),
    JSON.stringify([
      { path: "/agents/mi/dreaming/settings", body: undefined, method: undefined },
      {
        path: "/agents/mi/dreaming/settings",
        body: { enabled: true, sleep_time: "23:00", wake_time: "07:00", expected_version: 2 },
        method: "PUT",
      },
      { path: "/agents/mi/dreaming/status", body: undefined, method: undefined },
      { path: "/agents/mi/dreaming/wake", body: {}, method: "POST" },
      { path: "/agents/mi/dreaming/journal?limit=10&cursor=abc", body: undefined, method: undefined },
      { path: "/agents/mi/dreaming/journal/run-1", body: undefined, method: undefined },
      { path: "/agents/mi/dreaming/rollback", body: { domain: "cognitive" }, method: "POST" },
      { path: "/agents/mi/dreaming/reset-habits", body: { scope: "all" }, method: "POST" },
    ]),
  );
});
