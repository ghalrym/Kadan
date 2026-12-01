import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const cardSource = ts.transpileModule(
  readFileSync(new URL("./SleepDreamingCard.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;

const dreamingSource = ts.transpileModule(
  readFileSync(new URL("../dreaming.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS } },
).outputText;

const settle = () => new Promise((resolve) => setImmediate(resolve));

function mountCard({
  initialSettings = {
    agent_key: "mi",
    enabled: false,
    sleep_time: "23:00",
    wake_time: "07:00",
    timezone: null,
    effective_timezone: "America/New_York",
    web_curiosity_enabled: true,
    deferred_until: null,
    woken_early_until: null,
    version: 1,
    created_at: "2026-11-30T00:00:00Z",
    updated_at: "2026-11-30T00:00:00Z",
  },
  initialStatus = {
    agent_key: "mi",
    enabled: false,
    phase: "awake",
    active_stage: null,
    active_run_id: null,
    active_run_status: null,
    timezone: "America/New_York",
    next_bedtime_at: null,
    next_bedtime_local: null,
    next_wake_at: null,
    next_wake_local: null,
    sleep_window_start: null,
    sleep_window_end: null,
    minutes_until_bedtime: null,
    queued_message_count: 0,
    deferred: false,
    woken_early: false,
    web_curiosity_enabled: true,
  },
  onOpenJournal,
} = {}) {
  const slots = [];
  const effects = [];
  const updates = [];
  let wakes = 0;
  let currentSettings = { ...initialSettings };
  let currentStatus = { ...initialStatus };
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
    "lucide-react": { BookOpen: "BookOpen", Moon: "Moon", Sun: "Sun" },
    "../dreaming": {
      ...dreamingExports,
      async getDreamingSettings() {
        return currentSettings;
      },
      async getDreamingStatus() {
        return currentStatus;
      },
      async updateDreamingSettings(_key, patch) {
        updates.push(patch);
        currentSettings = {
          ...currentSettings,
          ...patch,
          version: currentSettings.version + 1,
        };
        return currentSettings;
      },
      async wakeAgentEarly() {
        wakes += 1;
        currentStatus = { ...currentStatus, phase: "awake", woken_early: true };
        return { woken: true, interrupted_run_id: null, status: currentStatus };
      },
    },
    "../ProblemMessage": { default: "ProblemMessage" },
    "../problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "../ui": { Button: "Button", Loading: "Loading", Notice: "Notice", StatusPill: "StatusPill" },
  };

  const exports = {};
  runInNewContext(cardSource, {
    exports,
    require: (name) => {
      assert.ok(name in modules, `Unexpected require(${name})`);
      return modules[name];
    },
  });

  function render() {
    cursor = 0;
    tree = exports.default({ agentKey: "mi", agentName: "Mi", onOpenJournal });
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
    updates,
    get wakes() {
      return wakes;
    },
    find: (predicate) => elements().find(predicate),
    switches: () => elements().filter((node) => node.type === "input" && node.props?.role === "switch"),
    timeInputs: () => elements().filter((node) => node.type === "input" && node.props?.type === "time"),
    button: (label) =>
      elements().find(
        (node) =>
          (node.type === "button" || node.type === "Button") &&
          textOf(node).includes(label),
      ),
  };
}

test("opt-in switch reveals bedtime/wake-time pickers and overnight web reading toggle, then saves cleanly", async () => {
  let journalOpened = false;
  const view = mountCard({ onOpenJournal: () => { journalOpened = true; } });
  await view.init();

  // Initially opt-in is off, so only the main switch shows and time pickers stay hidden.
  assert.equal(view.switches().length, 1);
  assert.equal(view.timeInputs().length, 0);
  assert.ok(view.textOf(view.elements()[0]).includes("Let your agent sleep and dream"));

  // Toggle on "Let your agent sleep and dream".
  view.switches()[0].props.onChange({ target: { checked: true } });
  view.render();

  assert.equal(view.switches().length, 2);
  assert.equal(view.timeInputs().length, 2);
  assert.ok(view.textOf(view.elements()[0]).includes("Overnight web reading"));
  assert.ok(view.textOf(view.elements()[0]).includes("America/New_York"));

  // Update bedtime to 22:30, wake time to 06:30, and disable web reading.
  view.timeInputs()[0].props.onChange({ target: { value: "22:30" } });
  view.timeInputs()[1].props.onChange({ target: { value: "06:30" } });
  view.switches()[1].props.onChange({ target: { checked: false } });
  view.render();

  await view.find((node) => node.type === "form").props.onSubmit({ preventDefault() {} });
  await settle();
  view.render();

  assert.equal(
    JSON.stringify(view.updates),
    JSON.stringify([
      {
        enabled: true,
        sleep_time: "22:30",
        wake_time: "06:30",
        web_curiosity_enabled: false,
        expected_version: 1,
      },
    ]),
  );
  assert.ok(view.textOf(view.find((node) => node.type === "Notice")).includes("10:30 PM"));

  // Dream journal button triggers callback.
  view.button("Dream journal").props.onClick();
  assert.equal(journalOpened, true);
});

test("identical bedtime and wake time shows plain-language validation error and disables save", async () => {
  const view = mountCard({
    initialSettings: {
      agent_key: "mi",
      enabled: true,
      sleep_time: "23:00",
      wake_time: "07:00",
      timezone: null,
      effective_timezone: "UTC",
      web_curiosity_enabled: true,
      deferred_until: null,
      woken_early_until: null,
      version: 3,
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:00Z",
    },
  });
  await view.init();

  view.timeInputs()[1].props.onChange({ target: { value: "23:00" } });
  view.render();

  const alert = view.find((node) => node.props?.role === "alert");
  assert.equal(view.textOf(alert), "Bedtime and wake time must be different.");
  assert.equal(view.button("Save schedule").props.disabled, true);
});

test("sleeping status shows Wake up early button and calls wakeAgentEarly", async () => {
  const view = mountCard({
    initialSettings: {
      agent_key: "mi",
      enabled: true,
      sleep_time: "23:00",
      wake_time: "07:00",
      timezone: null,
      effective_timezone: "UTC",
      web_curiosity_enabled: true,
      deferred_until: null,
      woken_early_until: null,
      version: 2,
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:00Z",
    },
    initialStatus: {
      agent_key: "mi",
      enabled: true,
      phase: "sleeping",
      active_stage: "web_research",
      active_run_id: "run-1",
      active_run_status: "running",
      timezone: "UTC",
      next_bedtime_at: null,
      next_bedtime_local: null,
      next_wake_at: "2026-12-01T07:00:00Z",
      next_wake_local: "7:00 AM",
      sleep_window_start: "2026-11-30T23:00:00Z",
      sleep_window_end: "2026-12-01T07:00:00Z",
      minutes_until_bedtime: null,
      queued_message_count: 1,
      deferred: false,
      woken_early: false,
      web_curiosity_enabled: true,
    },
  });
  await view.init();

  const pill = view.find((node) => node.type === "StatusPill");
  assert.ok(view.textOf(pill).includes("Sleeping until 7:00 AM"));
  const wakeBtn = view.button("Wake up early");
  assert.ok(wakeBtn);

  await wakeBtn.props.onClick();
  await settle();
  view.render();

  assert.equal(view.wakes, 1);
  assert.equal(view.button("Wake up early"), undefined);
});
