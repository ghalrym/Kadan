import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const transpiledCache = new Map();

function loadTs(filename, mocks) {
  let source = transpiledCache.get(filename);
  if (source === undefined) {
    source = ts.transpileModule(
      readFileSync(new URL(filename, import.meta.url), "utf8"),
      {
        compilerOptions: {
          module: ts.ModuleKind.CommonJS,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
        },
      },
    ).outputText;
    transpiledCache.set(filename, source);
  }
  const exports = {};
  runInNewContext(source, {
    exports,
    require: name => {
      assert.ok(name in mocks, `Unexpected require(${name}) in ${filename}`);
      return mocks[name];
    },
    URLSearchParams,
    setTimeout: () => 0,
    clearTimeout() {},
  });
  return exports;
}

const plain = value => JSON.parse(JSON.stringify(value));

function createApiRecorder() {
  const calls = [];
  const nextResponses = [];
  return {
    calls,
    queue(value) {
      nextResponses.push(value);
    },
    module: {
      ApiError: class ApiError extends Error {
        constructor(message, status, code) {
          super(message);
          this.status = status;
          this.code = code;
        }
      },
      agentPath: key => `/agents/${encodeURIComponent(key)}`,
      async api(path, body, method) {
        calls.push({ path, body, method });
        const next = nextResponses.shift();
        if (next instanceof Error) throw next;
        return next;
      },
    },
  };
}

function elements(node) {
  if (!node || typeof node !== "object") return [];
  if (typeof node.type === "function") return elements(node.type(node.props ?? {}));
  return [node, ...[node.props?.children, node.props?.actions, node.props?.action].flat(Infinity).flatMap(child => elements(child ?? null))];
}

function textOf(node) {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  if (typeof node.type === "function") return textOf(node.type(node.props ?? {}));
  return [node.props?.children, node.props?.actions, node.props?.action].flat(Infinity).map(textOf).join("");
}

const recorder = createApiRecorder();
const routines = loadTs("./routines.ts", { "./api": recorder.module });
const problem = loadTs("./problem.ts", {});
const problemJsx = (type, props) => ({ type, props });
const problemMocks = {
  "./problem": problem,
  "./ProblemMessage": loadTs("./ProblemMessage.tsx", {
    "react/jsx-runtime": { jsx: problemJsx, jsxs: problemJsx },
    "lucide-react": { X: "X" },
    "./problem": problem,
  }),
  "./ui": loadTs("./ui.tsx", {
    "react/jsx-runtime": { jsx: problemJsx, jsxs: problemJsx },
    "lucide-react": { X: "X" },
    "./confirmLabels": loadTs("./confirmLabels.ts", {}),
  }),
  "./work": loadTs("./work.ts", { "./api": recorder.module }),
};

// ── Schedule Payload Construction & Round-trips ──────────────────────────────

test("buildSchedulePayload builds once_exact, once_timer, recurring_fixed, and recurring_fuzzy without forbidden extra fields", () => {
  const base = routines.defaultScheduleFormState(new Date("2026-11-29T12:00:00Z"));

  const exact = routines.buildSchedulePayload(
    { ...base, mode: "once_exact", date: "2026-12-01", time: "20:00" },
    "America/New_York",
  );
  assert.deepEqual(plain(exact.schedule), {
    kind: "once_exact",
    local_datetime: "2026-12-01T20:00",
    timezone: "America/New_York",
  });

  const timerMin = routines.buildSchedulePayload({
    ...base,
    mode: "once_timer",
    timerAmount: 45,
    timerUnit: "minutes",
  });
  assert.deepEqual(plain(timerMin.schedule), {
    kind: "once_timer",
    duration_seconds: 2700,
  });

  const timerHr = routines.buildSchedulePayload({
    ...base,
    mode: "once_timer",
    timerAmount: 2,
    timerUnit: "hours",
  });
  assert.deepEqual(plain(timerHr.schedule), {
    kind: "once_timer",
    duration_seconds: 7200,
  });

  const fixedDaily = routines.buildSchedulePayload(
    { ...base, mode: "recurring", cadence: "daily", time: "08:00", fuzzy: false },
    "America/New_York",
  );
  assert.deepEqual(plain(fixedDaily.schedule), {
    kind: "recurring_fixed",
    cadence: "daily",
    time_of_day: "08:00",
    timezone: "America/New_York",
  });
  assert.equal("interval_minutes" in fixedDaily.schedule, false);
  assert.equal("weekdays" in fixedDaily.schedule, false);

  const fuzzyWeeklyDefault = routines.buildSchedulePayload(
    {
      ...base,
      mode: "recurring",
      cadence: "weekly",
      time: "09:30",
      weekdays: [4, 0, 2, 0],
      fuzzy: true,
      jitterMinutes: routines.DEFAULT_FUZZY_JITTER_MINUTES,
    },
    "America/New_York",
  );
  assert.deepEqual(plain(fuzzyWeeklyDefault.schedule), {
    kind: "recurring_fuzzy",
    cadence: "weekly",
    time_of_day: "09:30",
    weekdays: [0, 2, 4],
    jitter_minutes: 10,
    timezone: "America/New_York",
  });

  const fuzzyIntervalCustom = routines.buildSchedulePayload(
    {
      ...base,
      mode: "recurring",
      cadence: "interval",
      intervalAmount: 3,
      intervalUnit: "hours",
      fuzzy: true,
      jitterMinutes: 25,
    },
    "America/New_York",
  );
  assert.deepEqual(plain(fuzzyIntervalCustom.schedule), {
    kind: "recurring_fuzzy",
    cadence: "interval",
    interval_minutes: 180,
    jitter_minutes: 25,
  });
  assert.equal("timezone" in fuzzyIntervalCustom.schedule, false);
  assert.equal("time_of_day" in fuzzyIntervalCustom.schedule, false);

  const monthly = routines.buildSchedulePayload(
    { ...base, mode: "recurring", cadence: "monthly", dayOfMonth: 15, time: "10:00", fuzzy: false },
    "UTC",
  );
  assert.deepEqual(plain(monthly.schedule), {
    kind: "recurring_fixed",
    cadence: "monthly",
    day_of_month: 15,
    time_of_day: "10:00",
    timezone: "UTC",
  });
});

test("buildSchedulePayload rejects invalid inputs with plain-language messages and round-trips via scheduleToFormState", () => {
  const base = routines.defaultScheduleFormState();
  assert.match(
    routines.buildSchedulePayload({ ...base, mode: "recurring", cadence: "weekly", weekdays: [] }).error,
    /at least one day/i,
  );
  assert.match(
    routines.buildSchedulePayload({ ...base, mode: "recurring", fuzzy: true, jitterMinutes: 240 }).error,
    /1 to 180 minutes/i,
  );
  assert.match(
    routines.buildSchedulePayload({ ...base, mode: "once_timer", timerAmount: 0 }).error,
    /whole number/i,
  );

  const fuzzy = {
    kind: "recurring_fuzzy",
    cadence: "weekly",
    time_of_day: "07:45",
    weekdays: [1, 3],
    jitter_minutes: 15,
    timezone: "UTC",
  };
  const parsed = routines.scheduleToFormState(fuzzy);
  assert.equal(parsed.mode, "recurring");
  assert.equal(parsed.cadence, "weekly");
  assert.equal(parsed.time, "07:45");
  assert.deepEqual(plain(parsed.weekdays), [1, 3]);
  assert.equal(parsed.fuzzy, true);
  assert.equal(parsed.jitterMinutes, 15);
});

// ── Plain-language Time Formatting, Grouping & Search ────────────────────────

test("formatRoutineNextRun produces plain-language relative and local labels without jargon", () => {
  const now = Date.parse("2026-11-29T18:00:00Z"); // 1:00 PM EST
  const schedule = { kind: "recurring_fixed", cadence: "daily", time_of_day: "20:00", timezone: "America/New_York" };

  assert.equal(
    routines.formatRoutineNextRun({ next_run_at: "2026-11-29T18:42:00Z", schedule }, "America/New_York", now),
    "In 42 min",
  );
  assert.equal(
    routines.formatRoutineNextRun({ next_run_at: "2026-11-30T01:00:00Z", schedule }, "America/New_York", now),
    "Today 8:00 PM",
  );
  assert.equal(
    routines.formatRoutineNextRun({ next_run_at: "2026-11-30T13:00:00Z", schedule }, "America/New_York", now),
    "Tomorrow 8:00 AM",
  );
  const later = routines.formatRoutineNextRun(
    { next_run_at: "2026-12-04T14:30:00Z", schedule },
    "America/New_York",
    now,
  );
  assert.match(later, /Dec 4/);
  assert.match(later, /9:30 AM/);
});

test("formatPlainScheduleSummary formats schedules in plain language with zero cron syntax", () => {
  assert.equal(
    routines.formatPlainScheduleSummary(
      { kind: "once_timer", duration_seconds: 1800 },
      new Date(2026, 11, 1, 15, 0).getTime(),
    ),
    "Once, today at 3:30 PM",
  );
  assert.equal(
    routines.formatPlainScheduleSummary(
      { kind: "once_timer", duration_seconds: 1800, run_at: new Date(2026, 11, 2, 8, 5).toISOString() },
      new Date(2026, 11, 1, 15, 0).getTime(),
    ),
    "Once, tomorrow at 8:05 AM",
  );
  assert.equal(
    routines.formatPlainScheduleSummary(
      { kind: "once_exact", local_datetime: "2026-12-04T09:00" },
      new Date(2026, 11, 1, 15, 0).getTime(),
    ),
    "Once, Fri, Dec 4 at 9:00 AM",
  );
  assert.equal(
    routines.formatPlainScheduleSummary({ kind: "recurring_fixed", cadence: "weekdays", time_of_day: "09:00" }),
    "Every weekday at 9:00 AM",
  );
  assert.equal(
    routines.formatPlainScheduleSummary({ kind: "recurring_fixed", cadence: "interval", interval_minutes: 120 }),
    "Every 2 hours",
  );
  assert.equal(
    routines.formatPlainScheduleSummary({ kind: "recurring_fuzzy", cadence: "interval", interval_minutes: 60, jitter_minutes: 5 }),
    "About every hour",
  );
  assert.equal(
    routines.formatPlainScheduleSummary({ kind: "recurring_fixed", cadence: "monthly", day_of_month: 22, time_of_day: "07:00" }),
    "Every month on the 22nd at 7:00 AM",
  );
  assert.equal(
    routines.formatPlainScheduleSummary({
      kind: "recurring_fuzzy",
      cadence: "daily",
      time_of_day: "08:00",
      jitter_minutes: 10,
    }),
    "Every day around 8:00 AM",
  );
  assert.equal(
    routines.formatPlainScheduleSummary({
      kind: "recurring_fixed",
      cadence: "weekly",
      time_of_day: "14:15",
      weekdays: [0, 4],
    }),
    "Every Mon and Fri at 2:15 PM",
  );
});

test("groupRoutinesByBucket splits upcoming vs later sorted soonest first, and search filters routines and runs", () => {
  const list = [
    {
      id: "later-2",
      title: "Quarter close",
      instructions: "Prepare quarterly report.",
      schedule: { kind: "recurring_fixed", cadence: "monthly", day_of_month: 28, time_of_day: "09:00" },
      schedule_summary: "Monthly (day 28) at 9:00 AM",
      bucket: "later",
      next_run_at: "2026-12-28T14:00:00Z",
    },
    {
      id: "up-2",
      title: "Evening digest",
      instructions: "Summarize today's updates.",
      schedule: { kind: "recurring_fixed", cadence: "daily", time_of_day: "20:00" },
      schedule_summary: "Daily at 8:00 PM",
      bucket: "upcoming",
      next_run_at: "2026-11-30T01:00:00Z",
    },
    {
      id: "up-1",
      title: "Afternoon timer",
      instructions: "Remind me about laundry.",
      schedule: { kind: "once_timer", duration_seconds: 1200 },
      schedule_summary: "Timer (20 minutes)",
      bucket: "upcoming",
      next_run_at: "2026-11-29T19:20:00Z",
    },
    {
      id: "later-1",
      title: "Weekly standup prep",
      instructions: "Draft notes for Monday standup.",
      schedule: { kind: "recurring_fixed", cadence: "weekly", weekdays: [0], time_of_day: "08:30" },
      schedule_summary: "Weekly (Monday) at 8:30 AM",
      bucket: "later",
      next_run_at: "2026-12-07T13:30:00Z",
    },
  ];
  const grouped = routines.groupRoutinesByBucket(list);
  assert.deepEqual(plain(grouped.upcoming.map(r => r.id)), ["up-1", "up-2"]);
  assert.deepEqual(plain(grouped.later.map(r => r.id)), ["later-1", "later-2"]);

  assert.equal(routines.matchesRoutineQuery(list[2], "laundry"), true);
  assert.equal(routines.matchesRoutineQuery(list[2], "quarterly"), false);

  const run = {
    id: "run-1",
    source: "heartbeat",
    routine_title_snapshot: "Heartbeat check",
    status: "failed",
    error: "Local service timed out.",
  };
  assert.equal(routines.matchesRoutineRunQuery(run, "heartbeat"), true);
  assert.equal(routines.matchesRoutineRunQuery(run, "failed"), true);
  assert.equal(routines.matchesRoutineRunQuery(run, "timed out"), true);
  assert.equal(routines.matchesRoutineRunQuery(run, "unrelated"), false);
});

// ── API Endpoints & Methods ──────────────────────────────────────────────────

test("routines API functions target exact Kadan backend routes", async () => {
  recorder.calls.length = 0;
  recorder.queue({ host_timezone: "UTC", items: [] });
  await routines.listRoutines("mi", "morning");
  recorder.queue({ id: "r1" });
  await routines.createRoutine("mi", {
    title: "Morning",
    instructions: "Say hi",
    schedule: { kind: "once_timer", duration_seconds: 60 },
    only_when_idle: true,
  });
  recorder.queue({ routine: { id: "r1" }, host_timezone: "UTC", recent_runs: [] });
  await routines.getRoutine("mi", "r1");
  recorder.queue({ id: "r1" });
  await routines.updateRoutine("mi", "r1", { title: "Updated", expected_version: 1 });
  recorder.queue(undefined);
  await routines.cancelRoutine("mi", "r1", 2);
  recorder.queue({ items: [], total: 0, has_more: false, next_cursor: null, unread_failed_count: 0 });
  await routines.listRoutineRuns("mi", { bucket: "settled", limit: 25, cursor: "abc" });
  recorder.queue({ id: "run1" });
  await routines.getRoutineRun("mi", "run1");
  recorder.queue({ id: "run1", status: "cancelled" });
  await routines.stopRoutineRun("mi", "run1");
  recorder.queue({ run: { id: "run1" }, unread_failed_count: 0 });
  await routines.acknowledgeRoutineRun("mi", "run1");
  recorder.queue({ agent_key: "mi", pulsing: true });
  await routines.getHeartbeatState("mi");

  assert.deepEqual(
    recorder.calls.map(c => [c.method ?? "GET", c.path]),
    [
      ["GET", "/agents/mi/routines?q=morning"],
      ["POST", "/agents/mi/routines"],
      ["GET", "/agents/mi/routines/r1"],
      ["PUT", "/agents/mi/routines/r1"],
      ["DELETE", "/agents/mi/routines/r1?expected_version=2"],
      ["GET", "/agents/mi/routine-runs?bucket=settled&limit=25&cursor=abc"],
      ["GET", "/agents/mi/routine-runs/run1"],
      ["POST", "/agents/mi/routine-runs/run1/stop"],
      ["POST", "/agents/mi/routine-runs/run1/acknowledge"],
      ["GET", "/agents/mi/heartbeat"],
    ],
  );
});

// ── Pet Heartbeat Thinking Mood Priority ─────────────────────────────────────

test("resolveChatPetRestingMood pulses waiting when idle, and yields to active chat work or drafting", () => {
  assert.equal(
    routines.resolveChatPetRestingMood({
      statusLoaded: true,
      modelLoading: false,
      typing: false,
      generating: false,
      imagePending: false,
      chatReady: true,
      hasDraft: false,
      heartbeatPulsing: true,
    }),
    "waiting",
  );
  assert.equal(
    routines.resolveChatPetRestingMood({
      statusLoaded: true,
      modelLoading: false,
      typing: false,
      generating: false,
      imagePending: false,
      chatReady: true,
      hasDraft: false,
      heartbeatPulsing: false,
    }),
    "idle",
  );
  // Active interactive chat typing takes priority over heartbeat pulse.
  assert.equal(
    routines.resolveChatPetRestingMood({
      statusLoaded: true,
      modelLoading: false,
      typing: true,
      generating: true,
      imagePending: false,
      chatReady: true,
      hasDraft: false,
      heartbeatPulsing: true,
    }),
    "running",
  );
  // Drafting takes priority over heartbeat pulse.
  assert.equal(
    routines.resolveChatPetRestingMood({
      statusLoaded: true,
      modelLoading: false,
      typing: false,
      generating: false,
      imagePending: false,
      chatReady: true,
      hasDraft: true,
      heartbeatPulsing: true,
    }),
    "review",
  );
});

// ── RoutineDetailView & RoutineRunView Unit Tests ────────────────────────────

test("RoutineDetailView renders schedule, instructions, past runs, Edit and Delete (no Pause button)", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  const effects = [];
  let cursor = 0;

  const routineDetail = {
    routine: {
      id: "r1",
      agent_key: "mi",
      title: "Morning digest",
      instructions: "Check my reminders and summarize.",
      schedule: { kind: "recurring_fuzzy", cadence: "daily", time_of_day: "08:00", jitter_minutes: 10 },
      schedule_summary: "Daily at 8:00 AM (±10m)",
      only_when_idle: true,
      next_run_at: new Date(Date.now() + 30 * 60_000).toISOString(),
      next_run_local: "2026-11-29T14:30:00-05:00",
      bucket: "upcoming",
      last_run_at: null,
      version: 3,
      created_at: "2026-11-29T10:00:00Z",
      updated_at: "2026-11-29T10:00:00Z",
    },
    host_timezone: "America/New_York",
    recent_runs: [
      {
        id: "run-9",
        source: "routine",
        routine_id: "r1",
        routine_title_snapshot: "Morning digest",
        trigger_reason: "scheduled",
        scheduled_for: "2026-11-28T13:00:00Z",
        status: "completed",
        error: null,
        error_seen_at: null,
        posted_to_primary_chat: true,
        primary_chat_message_ids: ["m1"],
        started_at: "2026-11-28T13:00:00Z",
        finished_at: "2026-11-28T13:00:45Z",
        created_at: "2026-11-28T13:00:00Z",
        updated_at: "2026-11-28T13:00:45Z",
      },
    ],
  };

  const ranNow = [];
  const apiMocks = {
    ...routines,
    getRoutine: async () => routineDetail,
    runRoutineNow: async (agent, id) => {
      ranNow.push([agent, id]);
      return { ...routineDetail.recent_runs[0], id: "run-now-1", status: "queued" };
    },
  };

  const RoutineDetailView = loadTs("./RoutineDetailView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect: (fn, deps) => {
        const i = cursor++;
        const prev = slots[i];
        if (!prev || deps.some((v, idx) => v !== prev[idx])) {
          slots[i] = deps;
          effects.push(fn);
        }
      },
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./api": recorder.module,
    "./ActionMenu": { default: "ActionMenu" },
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./sidebarLabels": loadTs("./sidebarLabels.ts", {}),
    "./RoutineForm": { default: "RoutineForm" },
    ...problemMocks,
    "./routines": apiMocks,
  }).default;

  const openedRuns = [];
  const render = () => {
    cursor = 0;
    const tree = RoutineDetailView({
      agentKey: "mi",
      routineId: "r1",
      onOpenRun: id => openedRuns.push(id),
      onChanged() {},
      onCancelled() {},
    });
    effects.splice(0).forEach(fn => fn());
    return tree;
  };

  render();
  await new Promise(resolve => setImmediate(resolve));
  const tree = render();
  const text = textOf(tree);
  assert.ok(text.includes("Morning digest"));
  assert.ok(text.includes("Check my reminders and summarize."));
  assert.ok(text.includes("Every day around 8:00 AM"));
  assert.ok(text.includes("Next run: In about 30 min"));
  assert.equal(text.includes("~"), false);
  assert.ok(text.includes("Skips a run while you're chatting or a task is running."));
  assert.ok(text.includes("Past runs"));
  assert.ok(text.includes("Edit"));
  assert.ok(text.includes("Run now"));
  assert.equal(text.includes("Cancel"), false, "Deleting must never be called Cancel");
  assert.equal(text.includes("Pause"), false, "Routines must never expose a Pause button");

  const runRow = elements(tree).find(n => n.props?.className?.includes?.("routine-history-row"));
  runRow.props.onClick();
  assert.deepEqual(openedRuns, ["run-9"]);

  // Run now starts one run and opens it so its progress is visible.
  elements(tree).find(n => n.type === "button" && textOf(n).includes("Run now")).props.onClick();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(ranNow, [["mi", "r1"]]);
  assert.deepEqual(openedRuns, ["run-9", "run-now-1"]);

  // Delete lives in the header's More menu, never beside Run now.
  assert.equal(elements(tree).some(n => n.type === "button" && textOf(n).includes("Delete")), false);
  const more = elements(tree).find(n => n.type === "ActionMenu");
  const remove = more.props.items.find(item => item.label === "Delete routine");
  assert.equal(remove.danger, true);
  remove.onSelect();
  const dialog = elements(render()).find(n => n.type === "ConfirmDialog");
  assert.equal(dialog.props.title, 'Delete "Morning digest"?');
  assert.equal(dialog.props.message, "It won't run again. This can't be undone.");
  assert.equal(dialog.props.confirm, "Delete");
});

test("RoutineRunView renders audit transcript, View in chat, routine link, and auto-acknowledges unread failed runs", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  const effects = [];
  let cursor = 0;
  const acked = [];
  const openedRoutines = [];
  let openedChat = 0;

  const failedRun = {
    id: "run-fail-1",
    source: "routine",
    routine_id: "r1",
    routine_exists: true,
    routine_title_snapshot: "Morning digest",
    trigger_reason: "scheduled",
    scheduled_for: "2026-11-29T13:00:00Z",
    instructions_snapshot: "Check notes and send summary.",
    status: "failed",
    error: "This run couldn't finish because a local Kadan service was unavailable or timed out.",
    error_details: "ConnectionError: upstream timeout",
    error_seen_at: null,
    posted_to_primary_chat: true,
    primary_chat_message_ids: ["m1"],
    started_at: "2026-11-29T13:00:00Z",
    finished_at: "2026-11-29T13:01:00Z",
    created_at: "2026-11-29T13:00:00Z",
    updated_at: "2026-11-29T13:01:00Z",
    transcript: [
      {
        kind: "assistant",
        created_at: "2026-11-29T13:00:10Z",
        content: "Checking your reminders now.",
        attachment_ids: [],
        call_id: null,
        tool: null,
        arguments: null,
        name: null,
        data: null,
      },
      {
        kind: "tool_call",
        created_at: "2026-11-29T13:00:12Z",
        content: null,
        attachment_ids: [],
        call_id: "c1",
        tool: "read_memory",
        arguments: { query: "reminders" },
        name: null,
        data: null,
      },
      {
        kind: "tool_result",
        created_at: "2026-11-29T13:00:14Z",
        content: null,
        attachment_ids: [],
        call_id: "c1",
        tool: "read_memory",
        arguments: null,
        name: null,
        data: { ok: false, error: "timed out" },
      },
    ],
    events: [
      {
        id: "ev1",
        kind: "work",
        content: "Background check completed.",
        created_at: "2026-11-29T13:00:30Z",
        consumed_at: "2026-11-29T13:00:31Z",
      },
    ],
  };

  const apiMocks = {
    ...routines,
    getRoutineRun: async () => failedRun,
    acknowledgeRoutineRun: async (_key, id) => {
      acked.push(id);
      return { run: { ...failedRun, error_seen_at: "2026-11-29T13:05:00Z" }, unread_failed_count: 0 };
    },
  };

  const RoutineRunView = loadTs("./RoutineRunView.tsx", {
    react: {
      useEffect: fn => effects.push(fn),
      useRef: initial => {
        const i = cursor++;
        return slots[i] ??= { current: initial };
      },
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./Markdown": { default: "Markdown" },
    ...problemMocks,
    "./routines": apiMocks,
  }).default;

  const acknowledgedEvents = [];
  const render = () => {
    cursor = 0;
    const tree = RoutineRunView({
      agentKey: "mi",
      runId: "run-fail-1",
      hostTimezone: "America/New_York",
      onOpenRoutine: id => openedRoutines.push(id),
      onOpenChat: () => { openedChat++; },
      onChanged() {},
      onAcknowledged: (run, count) => acknowledgedEvents.push({ id: run.id, count }),
    });
    effects.splice(0).forEach(fn => fn());
    return tree;
  };

  render();
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));
  const tree = render();
  const nodes = elements(tree);
  const text = textOf(tree);

  assert.deepEqual(acked, ["run-fail-1"]);
  assert.deepEqual(acknowledgedEvents, [{ id: "run-fail-1", count: 0 }]);
  assert.ok(text.includes("Morning digest"));
  assert.ok(text.includes("Failed"));
  assert.ok(text.includes("View in chat"));
  assert.ok(text.includes("Open routine"));
  assert.ok(text.includes("This run didn't finish."));
  assert.ok(text.includes("What happened"));
  assert.ok(text.includes("Checking your reminders now."));
  assert.ok(text.includes("Background check completed."));
  assert.ok(text.includes("Task update"));
  assert.ok(text.includes("Show 1 step"));
  assert.equal(text.includes("Read memory"), false, "steps stay hidden until Show steps");
  assert.equal(text.includes('"query"'), false, "no raw JSON by default");

  nodes.find(n => n.props?.className === "routine-source-link").props.onClick();
  assert.deepEqual(openedRoutines, ["r1"]);
  nodes.find(n => n.type === "button" && textOf(n).includes("View in chat")).props.onClick();
  assert.equal(openedChat, 1);

  nodes.find(n => n.type === "button" && textOf(n).includes("Show 1 step")).props.onClick();
  const opened = render();
  assert.ok(textOf(opened).includes("Read memory · Failed"));
  assert.ok(textOf(opened).includes("Hide steps"));
});

test("RoutineForm submits plain-language recurring_fuzzy schedule with optional title and only_when_idle", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  let cursor = 0;
  const submitted = [];

  const RoutineForm = loadTs("./RoutineForm.tsx", {
    react: {
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    ...problemMocks,
    "./routines": routines,
  }).default;

  const render = () => {
    cursor = 0;
    return RoutineForm({
      hostTimezone: "America/New_York",
      submitLabel: "Create routine",
      onSubmit: payload => { submitted.push(plain(payload)); },
    });
  };

  let tree = render();
  const findTextarea = root => elements(root).find(n => n.type === "textarea");
  findTextarea(tree).props.onChange({ target: { value: "Summarize my day every evening" } });
  tree = render();

  // Turn on "Vary the time a little" (first checkbox) and "Wait until I'm not chatting" (second).
  const checkboxes = elements(tree).filter(n => n.type === "input" && n.props?.type === "checkbox");
  assert.equal(checkboxes.length, 2);
  checkboxes[0].props.onChange({ target: { checked: true } });
  checkboxes[1].props.onChange({ target: { checked: true } });
  tree = render();

  assert.ok(textOf(tree).includes("Every day around 9:00 AM"));
  assert.ok(textOf(tree).includes("More options"));
  const form = elements(tree).find(n => n.type === "form");
  await form.props.onSubmit({ preventDefault() {} });

  assert.equal(submitted.length, 1);
  assert.deepEqual(submitted[0], {
    title: null,
    instructions: "Summarize my day every evening",
    schedule: {
      kind: "recurring_fuzzy",
      cadence: "daily",
      time_of_day: "09:00",
      jitter_minutes: 10,
      timezone: "America/New_York",
    },
    only_when_idle: true,
  });
});

test("RoutineDetailView reloads the routine on a 409 version conflict and asks to check it", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  const effects = [];
  let cursor = 0;
  let loads = 0;

  const baseDetail = {
    routine: {
      id: "r1",
      agent_key: "mi",
      title: "Evening summary",
      instructions: "Summarize today.",
      schedule: { kind: "recurring_fixed", cadence: "daily", time_of_day: "20:00" },
      schedule_summary: "Daily at 8:00 PM",
      only_when_idle: false,
      next_run_at: new Date(Date.now() + 3600_000).toISOString(),
      next_run_local: "2026-11-29T20:00:00-05:00",
      bucket: "upcoming",
      last_run_at: null,
      version: 2,
      created_at: "2026-11-29T10:00:00Z",
      updated_at: "2026-11-29T10:00:00Z",
    },
    host_timezone: "America/New_York",
    recent_runs: [],
  };

  const apiMocks = {
    ...routines,
    getRoutine: async () => {
      loads++;
      return { ...baseDetail, routine: { ...baseDetail.routine, version: baseDetail.routine.version + loads - 1 } };
    },
    updateRoutine: async () => {
      throw new recorder.module.ApiError("Conflict", 409, "version_conflict");
    },
  };

  const RoutineDetailView = loadTs("./RoutineDetailView.tsx", {
    react: {
      useCallback: fn => fn,
      useEffect: (fn, deps) => {
        const i = cursor++;
        const prev = slots[i];
        if (!prev || deps.some((v, idx) => v !== prev[idx])) {
          slots[i] = deps;
          effects.push(fn);
        }
      },
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./api": recorder.module,
    "./ActionMenu": { default: "ActionMenu" },
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./sidebarLabels": loadTs("./sidebarLabels.ts", {}),
    "./RoutineForm": { default: "RoutineForm" },
    ...problemMocks,
    "./routines": apiMocks,
  }).default;

  const render = () => {
    cursor = 0;
    const tree = RoutineDetailView({
      agentKey: "mi",
      routineId: "r1",
      onOpenRun() {},
      onChanged() {},
      onCancelled() {},
    });
    effects.splice(0).forEach(fn => fn());
    return tree;
  };

  render();
  await new Promise(resolve => setImmediate(resolve));
  let tree = render();
  elements(tree).find(n => n.type === "button" && textOf(n).includes("Edit")).props.onClick();
  tree = render();

  const formEl = elements(tree).find(n => n.type === "RoutineForm");
  await formEl.props.onSubmit({
    title: "Evening summary",
    instructions: "Summarize today carefully.",
    schedule: baseDetail.routine.schedule,
    only_when_idle: false,
  });
  tree = render();

  await new Promise(resolve => setImmediate(resolve));
  tree = render();
  assert.equal(loads, 2, "the latest version loads without a button");
  const text = textOf(tree);
  assert.ok(text.includes("This routine changed while you were editing. Check the latest version and save again."));
  assert.equal(text.includes("Reload"), false);
  const reloadedForm = elements(tree).find(n => n.type === "RoutineForm");
  assert.ok(reloadedForm, "stays in the editor");
  assert.equal(reloadedForm.props.initialInstructions, "Summarize today.");
});

test("mergeSettledRunsRefresh preserves older pages loaded via Show more across background refreshes and resets on explicit reset", () => {
  const runSummary = (id, errorSeenAt = null) => ({
    id,
    source: "routine",
    routine_id: "r1",
    routine_title_snapshot: `Run ${id}`,
    trigger_reason: "scheduled",
    scheduled_for: null,
    status: "completed",
    error: null,
    error_seen_at: errorSeenAt,
    posted_to_primary_chat: false,
    primary_chat_message_ids: [],
    started_at: null,
    finished_at: null,
    created_at: "2026-11-29T10:00:00Z",
    updated_at: "2026-11-29T10:00:00Z",
  });

  // Load page 1, then click Show more to load page 2.
  let state = routines.mergeSettledRunsRefresh(routines.EMPTY_SETTLED_RUNS, {
    items: [runSummary("r3"), runSummary("r2")],
    total: 4,
    has_more: true,
    next_cursor: "cursor-page-2",
    unread_failed_count: 0,
  });
  state = routines.appendSettledRunsPage(state, {
    items: [runSummary("r1"), runSummary("r0")],
    total: 4,
    has_more: false,
    next_cursor: null,
    unread_failed_count: 0,
  });
  assert.deepEqual(plain(state.items.map(r => r.id)), ["r3", "r2", "r1", "r0"]);
  assert.equal(state.hasMore, false);
  assert.equal(state.nextCursor, null);

  // Background refresh returns a new run "r4" on page 1; older loaded items "r1" and "r0" must be preserved!
  const refreshed = routines.mergeSettledRunsRefresh(state, {
    items: [runSummary("r4"), runSummary("r3")],
    total: 5,
    has_more: true,
    next_cursor: "cursor-page-2-new",
    unread_failed_count: 0,
  });
  assert.deepEqual(plain(refreshed.items.map(r => r.id)), ["r4", "r3", "r2", "r1", "r0"]);
  assert.equal(refreshed.total, 5);
  assert.equal(refreshed.hasMore, false, "preserves deepest loaded page hasMore state");
  assert.equal(refreshed.nextCursor, null, "preserves deepest loaded page nextCursor");

  // Explicit reset (agent switch / manual refresh) returns cleanly to page 1.
  const reset = routines.mergeSettledRunsRefresh(
    refreshed,
    {
      items: [runSummary("r4"), runSummary("r3")],
      total: 5,
      has_more: true,
      next_cursor: "cursor-page-2-new",
      unread_failed_count: 0,
    },
    true,
  );
  assert.deepEqual(plain(reset.items.map(r => r.id)), ["r4", "r3"]);
  assert.equal(reset.hasMore, true);
  assert.equal(reset.nextCursor, "cursor-page-2-new");
});

test("RoutineRunView keeps live polling with retry on transient errors while a run is active", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  const effects = [];
  const timers = [];
  let cursor = 0;
  let changedCalls = 0;

  const baseRun = {
    id: "run-live-1",
    source: "routine",
    routine_id: "r1",
    routine_exists: true,
    routine_title_snapshot: "Live routine",
    trigger_reason: "scheduled",
    scheduled_for: "2026-11-29T13:00:00Z",
    instructions_snapshot: "Do live work.",
    status: "running",
    error: null,
    error_details: null,
    error_seen_at: null,
    posted_to_primary_chat: false,
    primary_chat_message_ids: [],
    started_at: "2026-11-29T13:00:00Z",
    finished_at: null,
    created_at: "2026-11-29T13:00:00Z",
    updated_at: "2026-11-29T13:00:00Z",
    transcript: [],
    events: [],
  };

  const responses = [
    baseRun,
    new Error("Temporary network hiccup"),
    { ...baseRun, status: "completed", finished_at: "2026-11-29T13:00:10Z" },
  ];

  const source = ts.transpileModule(
    readFileSync(new URL("./RoutineRunView.tsx", import.meta.url), "utf8"),
    {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        target: ts.ScriptTarget.ES2022,
        jsx: ts.JsxEmit.ReactJSX,
      },
    },
  ).outputText;
  const modExports = {};
  const modules = {
    react: {
      useEffect: (fn, deps) => {
        const i = cursor++;
        const prev = slots[i];
        if (!prev || deps.some((v, idx) => v !== prev[idx])) {
          slots[i] = deps;
          effects.push(fn);
        }
      },
      useRef: initial => {
        const i = cursor++;
        return slots[i] ??= { current: initial };
      },
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./Markdown": { default: "Markdown" },
    ...problemMocks,
    "./routines": {
      ...routines,
      getRoutineRun: async () => {
        const next = responses.shift();
        if (next instanceof Error) throw next;
        return next;
      },
    },
  };
  runInNewContext(source, {
    exports: modExports,
    require: name => {
      assert.ok(name in modules, name);
      return modules[name];
    },
    URLSearchParams,
    setTimeout: (cb, delay) => {
      timers.push({ cb, delay });
      return timers.length;
    },
    clearTimeout() {},
  });

  const RoutineRunView = modExports.default;
  const render = () => {
    cursor = 0;
    const tree = RoutineRunView({
      agentKey: "mi",
      runId: "run-live-1",
      hostTimezone: "UTC",
      onOpenRoutine() {},
      onOpenChat() {},
      onChanged: () => { changedCalls++; },
    });
    effects.splice(0).forEach(fn => fn());
    return tree;
  };

  // Poll 1: running -> schedules next poll.
  render();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(timers.length, 1);

  // Poll 2: transient error -> surfaces inline banner with Retry AND still schedules next poll!
  await timers.shift().cb();
  await new Promise(resolve => setImmediate(resolve));
  const errorTree = render();
  assert.ok(textOf(errorTree).includes("Live updates paused. Trying again…"));
  assert.ok(textOf(errorTree).includes("Temporary network hiccup"), "the original text stays under Details");
  assert.ok(elements(errorTree).some(n => n.type === "button" && textOf(n) === "Try again"));
  assert.equal(timers.length, 1, "transient error during active run must still schedule automatic retry poll");
  assert.ok(timers[0].delay >= 3000, "backs off poll delay on consecutive errors");

  // Poll 3: recovers and sees completed -> clears error, notifies parent, stops polling.
  await timers.shift().cb();
  await new Promise(resolve => setImmediate(resolve));
  const doneTree = render();
  assert.equal(textOf(doneTree).includes("Trying again…"), false);
  assert.equal(textOf(doneTree).includes("Running"), false);
  assert.ok(textOf(doneTree).includes("Finished:"));
  assert.equal(changedCalls, 1);
  assert.equal(timers.length, 0);
});

test("RoutineRunView that can't be opened offers Try again and Back to routines", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  const effects = [];
  let cursor = 0;
  let back = 0;
  const source = ts.transpileModule(readFileSync(new URL("./RoutineRunView.tsx", import.meta.url), "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  const modExports = {};
  const modules = {
    react: {
      useEffect: (fn, deps) => {
        const i = cursor++;
        const prev = slots[i];
        if (!prev || deps.some((v, idx) => v !== prev[idx])) { slots[i] = deps; effects.push(fn); }
      },
      useRef: initial => { const i = cursor++; return slots[i] ??= { current: initial }; },
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./Markdown": { default: "Markdown" },
    ...problemMocks,
    "./routines": { ...routines, getRoutineRun: async () => { throw Object.assign(new Error("Not found"), { status: 404 }); } },
  };
  runInNewContext(source, {
    exports: modExports,
    require: name => { assert.ok(name in modules, name); return modules[name]; },
    URLSearchParams, setTimeout: () => 0, clearTimeout() {},
  });
  const render = () => {
    cursor = 0;
    const tree = modExports.default({
      agentKey: "mi", runId: "gone", onOpenRoutine() {}, onOpenChat() {}, onChanged() {},
      onBackToRoutines: () => { back++; },
    });
    effects.splice(0).forEach(fn => fn());
    return tree;
  };
  render();
  await new Promise(resolve => setImmediate(resolve));
  const tree = render();
  assert.ok(textOf(tree).includes("Can't open this routine run"));
  assert.ok(elements(tree).some(n => n.type === "button" && textOf(n) === "Try again"));
  const button = elements(tree).find(n => n.type === "button" && textOf(n) === "Back to routines");
  button.props.onClick();
  assert.equal(back, 1);
});

test("RoutineDetailView surfaces inline reload error and offers Back to routines on 404 after 409 conflict", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  const effects = [];
  let cursor = 0;
  let left = 0;

  const baseDetail = {
    routine: {
      id: "r1",
      agent_key: "mi",
      title: "Evening summary",
      instructions: "Summarize today.",
      schedule: { kind: "recurring_fixed", cadence: "daily", time_of_day: "20:00" },
      schedule_summary: "Daily at 8:00 PM",
      only_when_idle: false,
      next_run_at: new Date(Date.now() + 3600_000).toISOString(),
      next_run_local: "2026-11-29T20:00:00-05:00",
      bucket: "upcoming",
      last_run_at: null,
      version: 2,
      created_at: "2026-11-29T10:00:00Z",
      updated_at: "2026-11-29T10:00:00Z",
    },
    host_timezone: "America/New_York",
    recent_runs: [],
  };

  const getResponses = [
    baseDetail,
    new Error("Storage temporarily busy"),
    new recorder.module.ApiError("That routine could not be found.", 404, "routine_not_found"),
  ];

  const apiMocks = {
    ...routines,
    getRoutine: async () => {
      const next = getResponses.shift();
      if (next instanceof Error) throw next;
      return next;
    },
    updateRoutine: async () => {
      throw new recorder.module.ApiError("Conflict", 409, "version_conflict");
    },
  };

  const RoutineDetailView = loadTs("./RoutineDetailView.tsx", {
    react: {
      useEffect: (fn, deps) => {
        const i = cursor++;
        const prev = slots[i];
        if (!prev || deps.some((v, idx) => v !== prev[idx])) {
          slots[i] = deps;
          effects.push(fn);
        }
      },
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./api": recorder.module,
    "./ActionMenu": { default: "ActionMenu" },
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./sidebarLabels": loadTs("./sidebarLabels.ts", {}),
    "./RoutineForm": { default: "RoutineForm" },
    ...problemMocks,
    "./routines": apiMocks,
  }).default;

  const render = () => {
    cursor = 0;
    const tree = RoutineDetailView({
      agentKey: "mi",
      routineId: "r1",
      onOpenRun() {},
      onChanged() {},
      onCancelled: () => { left++; },
    });
    effects.splice(0).forEach(fn => fn());
    return tree;
  };

  render();
  await new Promise(resolve => setImmediate(resolve));
  let tree = render();
  elements(tree).find(n => n.type === "button" && textOf(n).includes("Edit")).props.onClick();
  tree = render();
  await elements(tree).find(n => n.type === "RoutineForm").props.onSubmit({
    title: "Evening summary",
    instructions: "Summarize today.",
    schedule: baseDetail.routine.schedule,
    only_when_idle: false,
  });
  tree = render();

  // The automatic reload hits a transient error: detail remains visible AND inline error is shown!
  await new Promise(resolve => setImmediate(resolve));
  tree = render();
  assert.ok(textOf(tree).includes("Storage temporarily busy"), "reload error must be visible even when detail exists");

  // Second reload hits 404: detail is cleared and plain-language not-found screen is shown.
  elements(tree).find(n => n.type === "button" && textOf(n).includes("Try again")).props.onClick();
  render();
  await new Promise(resolve => setImmediate(resolve));
  tree = render();
  assert.ok(textOf(tree).includes("Can't open this routine"));
  assert.ok(textOf(tree).includes("Can't find this routine."));
  assert.ok(textOf(tree).includes("That routine could not be found."), "the original text stays under Details");
  assert.equal(elements(tree).some(n => n.type === "button" && textOf(n) === "Try again"), false);
  const back = elements(tree).find(n => n.type === "button" && textOf(n) === "Back to routines");
  assert.ok(back);
  back.props.onClick();
  assert.equal(left, 1);
});

test("RoutineForm allows clearing and re-typing numeric inputs without snapping back", async () => {
  const jsx = (type, props) => ({ type, props });
  const slots = [];
  let cursor = 0;
  const submitted = [];

  const RoutineForm = loadTs("./RoutineForm.tsx", {
    react: {
      useState: initial => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], val => { slots[i] = typeof val === "function" ? val(slots[i]) : val; }];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    ...problemMocks,
    "./routines": routines,
  }).default;

  const render = () => {
    cursor = 0;
    return RoutineForm({
      hostTimezone: "America/New_York",
      submitLabel: "Create routine",
      onSubmit: payload => { submitted.push(plain(payload)); },
    });
  };

  let tree = render();
  elements(tree).find(n => n.type === "textarea").props.onChange({ target: { value: "Check timer" } });
  // Choose "Once, after a wait" in the one When list.
  const findWhen = root => elements(root).find(n => n.type === "select" && n.props?.id === "routine-when");
  findWhen(tree).props.onChange({ target: { value: "once_timer" } });
  tree = render();

  // Clear timer input completely — must stay "" and NOT snap back to "1".
  const findTimerInput = root =>
    elements(root).find(n => n.type === "input" && n.props?.["aria-label"] === "How long to wait");
  findTimerInput(tree).props.onChange({ target: { value: "" } });
  tree = render();
  assert.equal(findTimerInput(tree).props.value, "");

  // Submitting while blank shows a plain-language validation error and does not call onSubmit.
  await elements(tree).find(n => n.type === "form").props.onSubmit({ preventDefault() {} });
  tree = render();
  assert.equal(submitted.length, 0);
  assert.ok(textOf(tree).includes("Enter a whole number of minutes or hours."));

  // Typing "15" works cleanly and submits duration_seconds: 900.
  findTimerInput(tree).props.onChange({ target: { value: "15" } });
  tree = render();
  assert.equal(findTimerInput(tree).props.value, "15");
  await elements(tree).find(n => n.type === "form").props.onSubmit({ preventDefault() {} });
  assert.equal(submitted.length, 1);
  assert.deepEqual(submitted[0].schedule, { kind: "once_timer", duration_seconds: 900 });

  // Switch to Every day + Vary the time a little -> clear jitterMinutes to "" and re-type "20".
  findWhen(tree).props.onChange({ target: { value: "daily" } });
  tree = render();
  const fuzzyCheck = elements(tree).filter(n => n.type === "input" && n.props?.type === "checkbox")[0];
  fuzzyCheck.props.onChange({ target: { checked: true } });
  tree = render();

  const findJitterInput = root =>
    elements(root).find(n => n.type === "input" && n.props?.["aria-label"] === "Minutes to vary by");
  findJitterInput(tree).props.onChange({ target: { value: "" } });
  tree = render();
  assert.equal(findJitterInput(tree).props.value, "");
  assert.equal(textOf(tree).includes("NaN"), false);

  findJitterInput(tree).props.onChange({ target: { value: "20" } });
  tree = render();
  assert.equal(findJitterInput(tree).props.value, "20");
  await elements(tree).find(n => n.type === "form").props.onSubmit({ preventDefault() {} });
  assert.equal(submitted.length, 2);
  assert.equal(submitted[1].schedule.jitter_minutes, 20);
});


test("the When list maps to and from the schedule form", () => {
  const base = routines.defaultScheduleFormState(new Date("2026-11-29T12:00:00Z"));
  assert.equal(routines.routineWhen(base), "daily");
  assert.deepEqual(
    plain(routines.ROUTINE_WHEN_OPTIONS.map(o => o.label)),
    ["Every day", "Every weekday", "Every week", "Every month", "Every few hours", "Once, on a date", "Once, after a wait"],
  );
  const timer = routines.withRoutineWhen(base, "once_timer");
  assert.equal(timer.mode, "once_timer");
  assert.equal(routines.routineWhen(timer), "once_timer");
  const weekly = routines.withRoutineWhen(timer, "weekly");
  assert.equal(weekly.mode, "recurring");
  assert.equal(weekly.cadence, "weekly");
  assert.equal(routines.routineWhen(weekly), "weekly");
  for (const option of routines.ROUTINE_WHEN_OPTIONS) {
    assert.equal(routines.routineWhen(routines.withRoutineWhen(base, option.value)), option.value);
  }
});

test("routineRunSteps joins each action with its result and routineRunNotes keeps the agent's notes", () => {
  const entry = (kind, extra) => ({
    kind,
    created_at: "2026-11-29T13:00:00Z",
    content: null,
    attachment_ids: [],
    call_id: null,
    tool: null,
    arguments: null,
    name: null,
    data: null,
    ...extra,
  });
  const transcript = [
    entry("assistant", { content: "Looking now." }),
    entry("assistant", { content: "   " }),
    entry("tool_call", { call_id: "a", tool: "read_memory", arguments: { query: "x" } }),
    entry("tool_result", { call_id: "a", tool: "read_memory", data: { ok: true, items: [] } }),
    entry("tool_call", { call_id: "b", tool: "send.message", arguments: {} }),
    entry("tool_result", { call_id: "b", tool: "send.message", data: { error: "offline" } }),
    entry("event", { content: "Task finished", data: { id: 1 } }),
    entry("observation", { name: "page_seen" }),
  ];
  assert.deepEqual(plain(routines.routineRunNotes(transcript).map(n => n.content)), ["Looking now."]);
  const steps = plain(routines.routineRunSteps(transcript));
  assert.deepEqual(steps.map(s => [s.label, s.failed]), [
    ["Read memory", false],
    ["Send message", true],
    ["Task finished", false],
    ["Page seen", false],
  ]);
  assert.ok(steps[0].detail.includes('"query"') && steps[0].detail.includes('"items"'));
  assert.equal(steps[1].detail, '{\n  "error": "offline"\n}');
  assert.equal(steps[3].detail, "");
  assert.equal(routines.showStepsLabel(1), "Show 1 step");
  assert.equal(routines.showStepsLabel(4), "Show 4 steps");
});

test("run and source labels use plain words", () => {
  assert.equal(routines.routineRunStatusLabel("queued"), "Waiting to start");
  assert.equal(routines.routineRunStatusLabel("cancelled"), "Stopped");
  assert.equal(routines.routineSourceLabel("heartbeat"), "Automatic check-in");
  assert.equal(routines.routineSourceLabel("routine"), "Routine");
  assert.equal(routines.routineEventKindLabel("group_chat"), "Group Chat update");
});
