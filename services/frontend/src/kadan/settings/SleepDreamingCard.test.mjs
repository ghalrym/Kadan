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
  supportsDeepDreaming = true,
} = {}) {
  const slots = [];
  const effects = [];
  const updates = [];
  const rollbacks = [];
  const resets = [];
  let wakes = 0;
  let currentSettings = {
    deep_dreaming_enabled: false,
    only_when_idle_and_plugged_in: false,
    ...initialSettings,
  };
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
    "lucide-react": {
      BookOpen: "BookOpen",
      ChevronRight: "ChevronRight",
      Moon: "Moon",
      RotateCcw: "RotateCcw",
      Sun: "Sun",
    },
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
      async rollbackDreamingDomain(_key, domain) {
        rollbacks.push(domain);
        return {
          domain,
          previous_active_id: "old-2",
          active_adapter_id: "old-1",
          staging_cleared: false,
          message: `Restored the previous saved version of ${dreamingExports.dreamDomainLabel(domain)}.`,
        };
      },
      async resetDreamingHabits(_key, scope) {
        resets.push(scope);
        return {
          scope,
          cleared_domains: scope === "all" ? ["cognitive", "chat", "harness"] : [scope],
          deactivated_count: 1,
          cleared_staging_count: 0,
          message: `Reset ${scope} back to the clean baseline. Your memories and conversations were kept.`,
        };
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
    tree = exports.default({ agentKey: "mi", agentName: "Mi", supportsDeepDreaming, onOpenJournal });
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
    rollbacks,
    resets,
    get wakes() {
      return wakes;
    },
    find: (predicate) => elements().find(predicate),
    findAll: (predicate) => elements().filter(predicate),
    switches: () => elements().filter((node) => node.type === "input" && node.props?.role === "switch"),
    timeInputs: () => elements().filter((node) => node.type === "input" && node.props?.type === "time"),
    button: (label) =>
      elements().find(
        (node) =>
          (node.type === "button" || node.type === "Button") &&
          textOf(node).includes(label),
      ),
    buttons: (label) =>
      elements().filter(
        (node) =>
          (node.type === "button" || node.type === "Button") &&
          textOf(node).includes(label),
      ),
  };
}

test("opt-in switch reveals bedtime/wake-time pickers, web reading, and Deep Dreaming toggles, then saves cleanly", async () => {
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

  assert.equal(view.switches().length, 3);
  assert.equal(view.timeInputs().length, 2);
  assert.ok(view.textOf(view.elements()[0]).includes("Overnight web reading"));
  assert.ok(view.textOf(view.elements()[0]).includes("Deep Dreaming — adapt overnight to how you chat and work"));
  assert.ok(view.textOf(view.elements()[0]).includes("America/New_York"));

  // Enable Deep Dreaming to reveal the idle/plugged-in switch, then turn it on.
  view.switches()[2].props.onChange({ target: { checked: true } });
  view.render();
  assert.equal(view.switches().length, 4);
  assert.ok(view.textOf(view.elements()[0]).includes("Only run while computer is idle and plugged in"));
  view.switches()[3].props.onChange({ target: { checked: true } });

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
        deep_dreaming_enabled: true,
        only_when_idle_and_plugged_in: true,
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

test("shows plain-language Light Dreaming suitability guidance and warmup/staged progress notes", async () => {
  const view = mountCard({
    initialSettings: {
      agent_key: "mi",
      enabled: true,
      sleep_time: "23:00",
      wake_time: "07:00",
      timezone: null,
      effective_timezone: "UTC",
      web_curiosity_enabled: true,
      deep_dreaming_enabled: true,
      only_when_idle_and_plugged_in: false,
      deferred_until: null,
      woken_early_until: null,
      version: 2,
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:00Z",
    },
    initialStatus: {
      agent_key: "mi",
      enabled: true,
      phase: "awake",
      active_stage: null,
      active_run_id: null,
      active_run_status: null,
      timezone: "UTC",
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
      deep_dreaming_enabled: true,
      suitability: {
        supported: false,
        tier: "unsupported",
        recommended_residual_ffn_dim: null,
        recommended_lora_rank: 16,
        estimated_training_vram_bytes: 0,
        estimated_daytime_vram_bytes: 0,
        available_vram_bytes: null,
        total_vram_bytes: null,
        summary: "Light Dreaming is recommended on this computer.",
        recommend_light_dreaming: true,
      },
      domains: [
        {
          domain: "cognitive",
          example_count: 4,
          minimum_required: 25,
          ready: false,
          has_active_adapter: false,
          active_adapter_id: null,
          active_promoted_at: null,
          snapshot_count: 0,
          needs_rebuild: false,
          staging_status: "idle",
          staging_completed_steps: 0,
          staging_total_steps: 0,
        },
      ],
    },
  });
  await view.init();

  const text = view.textOf(view.elements()[0]);
  assert.ok(text.includes("Light Dreaming is recommended on this computer."));
  assert.ok(text.includes("Still getting to know you"));
  assert.ok(!/lora|vram|ffn|cuda/i.test(text));
});

test("tucked-away Recovery section stays collapsed by default and supports rollback/reset across all 4 scopes with confirmation", async () => {
  const view = mountCard({
    initialSettings: {
      agent_key: "mi",
      enabled: true,
      sleep_time: "23:00",
      wake_time: "07:00",
      timezone: null,
      effective_timezone: "UTC",
      web_curiosity_enabled: true,
      deep_dreaming_enabled: true,
      only_when_idle_and_plugged_in: false,
      deferred_until: null,
      woken_early_until: null,
      version: 2,
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:00Z",
    },
    initialStatus: {
      agent_key: "mi",
      enabled: true,
      phase: "awake",
      active_stage: null,
      active_run_id: null,
      active_run_status: null,
      timezone: "UTC",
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
      deep_dreaming_enabled: true,
      domains: [
        {
          domain: "cognitive",
          example_count: 30,
          minimum_required: 25,
          ready: true,
          has_active_adapter: true,
          active_adapter_id: "c1",
          active_promoted_at: "2026-12-01T00:00:00Z",
          snapshot_count: 2,
          needs_rebuild: false,
          staging_status: "paused",
          staging_completed_steps: 24,
          staging_total_steps: 96,
        },
        {
          domain: "chat",
          example_count: 30,
          minimum_required: 25,
          ready: true,
          has_active_adapter: true,
          active_adapter_id: "ch1",
          active_promoted_at: "2026-12-01T00:00:00Z",
          snapshot_count: 2,
          needs_rebuild: false,
          staging_status: "idle",
          staging_completed_steps: 0,
          staging_total_steps: 0,
        },
        {
          domain: "harness",
          example_count: 30,
          minimum_required: 25,
          ready: true,
          has_active_adapter: true,
          active_adapter_id: "h1",
          active_promoted_at: "2026-12-01T00:00:00Z",
          snapshot_count: 1,
          needs_rebuild: false,
          staging_status: "idle",
          staging_completed_steps: 0,
          staging_total_steps: 0,
        },
      ],
    },
  });
  await view.init();

  // Staged multi-night progress note displays cleanly, and Recovery starts collapsed.
  const initialText = view.textOf(view.elements()[0]);
  assert.ok(initialText.includes("Overnight learning is in progress for Thinking & learning (25% complete)"));
  assert.equal(view.button("Undo last update"), undefined);

  // Open Recovery disclosure.
  view.button("Recovery").props.onClick();
  view.render();

  const openText = view.textOf(view.elements()[0]);
  assert.ok(openText.includes("Thinking & learning"));
  assert.ok(openText.includes("Chat habits & learned topics"));
  assert.ok(openText.includes("Coding habits & technical topics"));
  assert.ok(openText.includes("Reset all"));

  // Click Undo last update for cognitive (first rollback button) -> requires confirmation.
  view.buttons("Undo last update")[0].props.onClick();
  view.render();
  assert.equal(view.rollbacks.length, 0);
  assert.ok(view.textOf(view.elements()[0]).includes("Your saved memories and chats stay untouched."));

  await view.button("Confirm").props.onClick();
  await settle();
  view.render();
  assert.deepEqual(view.rollbacks, ["cognitive"]);

  // Reset chat habits (second "Reset learned habits" button) -> confirm.
  view.buttons("Reset learned habits")[1].props.onClick();
  view.render();
  await view.button("Confirm").props.onClick();
  await settle();
  view.render();
  assert.deepEqual(view.resets, ["chat"]);

  // Reset harness habits (third "Reset learned habits" button) -> confirm.
  view.buttons("Reset learned habits")[2].props.onClick();
  view.render();
  await view.button("Confirm").props.onClick();
  await settle();
  view.render();
  assert.deepEqual(view.resets, ["chat", "harness"]);

  // Reset all -> confirm.
  view.button("Reset all learned habits").props.onClick();
  view.render();
  await view.button("Confirm").props.onClick();
  await settle();
  view.render();
  assert.deepEqual(view.resets, ["chat", "harness", "all"]);
});

test("supportsDeepDreaming=false hides Deep Dreaming toggles and Recovery while keeping Light Dreaming intact", async () => {
  const view = mountCard({
    supportsDeepDreaming: false,
    onOpenJournal: () => {},
    initialSettings: {
      agent_key: "mi",
      enabled: true,
      sleep_time: "23:00",
      wake_time: "07:00",
      timezone: null,
      effective_timezone: "America/New_York",
      web_curiosity_enabled: true,
      deep_dreaming_enabled: true,
      only_when_idle_and_plugged_in: true,
      deferred_until: null,
      woken_early_until: null,
      version: 1,
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:00Z",
    },
  });
  await view.init();

  // Only main sleep toggle + overnight web reading toggle show (no Deep Dreaming or idle/plugged-in switches).
  assert.equal(view.switches().length, 2);
  assert.equal(view.timeInputs().length, 2);
  const fullText = view.textOf(view.elements()[0]);
  assert.ok(fullText.includes("Let your agent sleep and dream"));
  assert.ok(fullText.includes("Overnight web reading"));
  assert.equal(fullText.includes("Deep Dreaming"), false);
  assert.equal(view.button("Recovery"), undefined);
  assert.ok(view.button("Dream journal"));
});
