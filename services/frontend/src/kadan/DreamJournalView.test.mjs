import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const viewSource = ts.transpileModule(
  readFileSync(new URL("./DreamJournalView.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;

const dreamingSource = ts.transpileModule(
  readFileSync(new URL("./dreaming.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;

const settle = () => new Promise((resolve) => setImmediate(resolve));

function mountJournal({ pages = [], detailsById = {} } = {}) {
  const slots = [];
  const effects = [];
  const listCalls = [];
  const detailCalls = [];
  let cursor = 0;
  let tree;

  const dreamingExports = {};
  runInNewContext(dreamingSource, {
    exports: dreamingExports,
    URLSearchParams,
    require: () => ({ agentPath: (k) => `/agents/${k}`, api: async () => ({}) }),
  });

  const react = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === "function" ? initial() : initial;
      return [
        slots[index],
        (value) => {
          slots[index] = typeof value === "function" ? value(slots[index]) : value;
        },
      ];
    },
    useCallback(fn, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!dependencies || !previous || dependencies.some((v, i) => v !== previous.dependencies[i])) {
        slots[index] = { fn, dependencies };
      }
      return slots[index].fn;
    },
    useEffect(effect, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!dependencies || !previous || dependencies.some((v, i) => v !== previous.dependencies[i])) {
        const slot = (slots[index] = { dependencies });
        effects.push(() => {
          slot.cleanup = effect();
        });
      }
    },
  };

  const jsx = (type, props) => ({ type, props });
  const modules = {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": {
      BookOpen: "BookOpen",
      ChevronRight: "ChevronRight",
      Globe: "Globe",
      Moon: "Moon",
      Sparkles: "Sparkles",
    },
    "./Markdown": { default: "Markdown" },
    "./dreaming": {
      ...dreamingExports,
      async listDreamJournal(_key, opts) {
        listCalls.push(opts);
        const pageIndex = opts?.cursor ? 1 : 0;
        return pages[pageIndex] ?? { items: [], total: 0, has_more: false, next_cursor: null };
      },
      async getDreamJournalEntry(_key, runId) {
        detailCalls.push(runId);
        return detailsById[runId];
      },
    },
    "./routines": {
      formatRunTimestamp: (iso) => `ts:${iso}`,
    },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./ui": {
      Button: "Button",
      EmptyState: "EmptyState",
      Loading: "Loading",
      Notice: "Notice",
      StatusPill: "StatusPill",
    },
  };

  const exports = {};
  runInNewContext(viewSource, {
    exports,
    require: (name) => {
      assert.ok(name in modules, `Unexpected require(${name})`);
      return modules[name];
    },
  });

  function render() {
    cursor = 0;
    tree = exports.default({ agentKey: "mi", agentName: "Mi", hostTimezone: "UTC" });
    effects.splice(0).forEach((effect) => effect());
  }

  function elements(node = tree) {
    if (!node || typeof node !== "object") return [];
    return [node, ...[node.props?.children].flat(Infinity).flatMap((child) => elements(child ?? null))];
  }

  function textOf(node) {
    if (typeof node === "string" || typeof node === "number") return String(node);
    if (!node || typeof node !== "object") return "";
    return [node.props?.children].flat(Infinity).map(textOf).join("");
  }

  return {
    async init() {
      render();
      await settle();
      render();
    },
    render,
    elements,
    textOf,
    listCalls,
    detailCalls,
    find: (predicate) => elements().find(predicate),
    findAll: (predicate) => elements().filter(predicate),
  };
}

test("DreamJournalView shows a plain-language empty state when no nights have run yet", async () => {
  const view = mountJournal({
    pages: [{ items: [], total: 0, has_more: false, next_cursor: null }],
  });
  await view.init();

  const empty = view.find((node) => node.type === "EmptyState");
  assert.ok(empty);
  assert.ok(view.textOf(empty).includes("No dream journal entries yet"));
});

test("DreamJournalView renders chat reflections, Work takeaways, topics read, skipped notices, and paginates older nights", async () => {
  const night1 = {
    id: "night-1",
    agent_key: "mi",
    sleep_window_start: "2026-11-29T23:00:00Z",
    sleep_window_end: "2026-11-30T07:00:00Z",
    status: "completed",
    current_stage: "dataset_curation",
    journal_summary: "Reflected on 2 chat corrections, refined 1 Work coding habit, and read up on Rust async traits.",
    journal_highlights: {
      chat_reflections: 2,
      work_takeaways: 1,
      memories_tidied: 3,
      topics_read: ["Rust async traits", "SQLite WAL"],
      notices: ["Overnight web reading stayed on public docs only."],
    },
    skip_reason: null,
    started_at: "2026-11-29T23:02:00Z",
    finished_at: "2026-11-30T01:15:00Z",
    created_at: "2026-11-29T23:02:00Z",
    updated_at: "2026-11-30T01:15:00Z",
  };
  const night2 = {
    id: "night-2",
    agent_key: "mi",
    sleep_window_start: "2026-11-28T23:00:00Z",
    sleep_window_end: "2026-11-29T07:00:00Z",
    status: "skipped",
    current_stage: null,
    journal_summary: null,
    journal_highlights: {},
    skip_reason: "offline",
    started_at: null,
    finished_at: null,
    created_at: "2026-11-29T07:00:00Z",
    updated_at: "2026-11-29T07:00:00Z",
  };

  const view = mountJournal({
    pages: [
      { items: [night1], total: 2, has_more: true, next_cursor: "cursor-2" },
      { items: [night2], total: 2, has_more: false, next_cursor: null },
    ],
    detailsById: { "night-2": night2 },
  });
  await view.init();

  // First night expands automatically with highlights, topics read, and notice.
  const fullText = view.textOf(view.elements()[0]);
  assert.ok(fullText.includes("2 chat reflections"));
  assert.ok(fullText.includes("1 Work takeaway"));
  assert.ok(fullText.includes("3 memories tidied"));
  assert.ok(fullText.includes("Rust async traits"));
  assert.ok(fullText.includes("SQLite WAL"));
  assert.ok(fullText.includes("Overnight web reading stayed on public docs only."));

  // Load older nights.
  const moreBtn = view.find(
    (node) => node.type === "Button" && view.textOf(node).includes("Show older nights"),
  );
  assert.ok(moreBtn);
  await moreBtn.props.onClick();
  await settle();
  view.render();

  assert.equal(view.listCalls.length, 2);
  assert.equal(view.listCalls[1].cursor, "cursor-2");

  // Expand the second (skipped) night and confirm offline skip notice + detail fetch.
  const toggles = view.findAll((node) => node.props?.className === "dream-journal-toggle");
  assert.equal(toggles.length, 2);
  toggles[1].props.onClick();
  await settle();
  view.render();

  assert.deepEqual(view.detailCalls, ["night-2"]);
  const secondText = view.textOf(view.elements()[0]);
  assert.ok(secondText.includes("Skipped because this computer was offline or asleep during bedtime."));
});

test("DreamJournalView shows subtle Deep Dreaming badge without cluttering with recovery buttons", async () => {
  const deepNight = {
    id: "night-deep",
    agent_key: "mi",
    sleep_window_start: "2026-12-01T23:00:00Z",
    sleep_window_end: "2026-12-02T07:00:00Z",
    status: "completed",
    current_stage: "rollout_gate",
    journal_summary: "Reflected on 1 chat correction. Completed and verified an overnight learning refresh.",
    journal_highlights: {
      chat_reflections: 1,
      deep_dreaming: { promoted_domain: "chat" },
    },
    skip_reason: null,
    started_at: "2026-12-01T23:05:00Z",
    finished_at: "2026-12-02T01:30:00Z",
    created_at: "2026-12-01T23:05:00Z",
    updated_at: "2026-12-02T01:30:00Z",
  };

  const view = mountJournal({
    pages: [{ items: [deepNight], total: 1, has_more: false, next_cursor: null }],
  });
  await view.init();

  const text = view.textOf(view.elements()[0]);
  assert.ok(text.includes("Deep Dreaming updated Chat habits & learned topics"));
  assert.ok(!text.includes("Undo last update"));
  assert.ok(!text.includes("Reset learned habits"));
});
