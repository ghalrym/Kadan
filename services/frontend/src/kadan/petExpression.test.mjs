import assert from "node:assert/strict";
import { test } from "node:test";
import { nextPetExpiry, resolveChatPetState, resolvePetReaction } from "./petExpression.ts";
import { resolvePetState } from "./pet.ts";

const now = Date.parse("2026-11-30T12:00:00Z");
const expiry = new Date(now + 1000).toISOString();
const expression = (state, source, conversation_id) => ({
  state, source, conversation_id, intensity: 2, expires_at: expiry,
  set_at: new Date(now).toISOString(),
});

test("sleep, work, decisions and heartbeat resolve in priority order", () => {
  const resolve = (resting, value) => resolveChatPetState(resting, {
    expression: value, heartbeatPulsing: true, conversationId: "chat",
  }, now);
  assert.equal(resolve("running", expression("dreaming", "sleep")), "dreaming");
  assert.equal(resolve("running", expression("writing", "activity")), "writing");
  assert.equal(resolve("review", expression("reading", "activity")), "review");
  assert.equal(resolve("running", expression("happy", "decision")), "running");
  assert.equal(resolve("idle", expression("happy", "decision", "chat")), "happy");
  assert.equal(resolve("idle", expression("happy", "decision", "another-chat")), "waiting");
});

test("the next deadline returns the pet to idle when expression and pulse expire", () => {
  const options = { expression: expression("happy", "decision"), heartbeatPulsing: true, pulseUntil: expiry };
  const deadline = nextPetExpiry(now, options.expression.expires_at, options.pulseUntil);
  assert.equal(deadline, now + 1000);
  assert.equal(resolveChatPetState("idle", options, deadline - 1), "happy");
  assert.equal(resolveChatPetState("idle", options, deadline), "idle");
  assert.equal(nextPetExpiry(deadline, expiry), Infinity);
});

test("an idle pat yields to work or sleep and uses the imported atlas fallback", () => {
  const reaction = resolvePetReaction("idle", "happy", true);
  assert.equal(reaction, "happy");
  assert.equal(resolvePetReaction("idle", undefined, true), "idle");
  assert.equal(resolvePetReaction("running", "happy", true), "running");
  assert.equal(resolvePetReaction("sleeping", "happy", true), "sleeping");
  for (const version of [1, 2]) {
    assert.equal(resolvePetState(reaction, version), "jumping");
    assert.equal(resolvePetState("dreaming", version), "idle");
    assert.equal(resolvePetState("writing", version), "running");
  }
});

test("the mood hook schedules expiry and plays a pat for the atlas cycle", async () => {
  const { readFileSync } = await import("node:fs");
  const { runInNewContext } = await import("node:vm");
  const { default: ts } = await import("typescript");
  const pet = await import("./pet.ts");
  const resolver = await import("./petExpression.ts");
  const exports = {};
  const slots = [];
  const timers = new Map();
  let cursor = 0;
  let time = now;
  class Clock extends Date {
    static now() { return time; }
  }
  const react = {
    useState(initial) {
      const index = cursor++;
      slots[index] ??= { value: typeof initial === "function" ? initial() : initial };
      return [slots[index].value, value => { slots[index].value = value; }];
    },
    useCallback: callback => callback,
    useEffect(effect, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (previous && dependencies.every((value, i) => value === previous.dependencies[i])) return;
      previous?.cleanup?.();
      slots[index] = { dependencies, cleanup: effect() };
    },
  };
  const modules = { react, "./pet": pet, "./petExpression": resolver, "react/jsx-runtime": {} };
  runInNewContext(ts.transpileModule(readFileSync(new URL("./Pet.tsx", import.meta.url), "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  }).outputText, {
    exports, require: name => modules[name], Date: Clock,
    matchMedia: () => ({}), addEventListener() {},
    setTimeout(callback, delay) {
      const key = Symbol();
      timers.set(key, { callback, at: time + delay });
      return key;
    },
    clearTimeout: key => timers.delete(key),
  });
  function advance(ms) {
    time += ms;
    for (const [key, timer] of timers) {
      if (timer.at > time) continue;
      timers.delete(key);
      timer.callback();
    }
  }
  const sheet = { version: 2, animations: [{ name: "jumping", durations: [40, 60] }] };
  const options = { expression: expression("happy", "decision") };
  function render(resting = "idle", input = options) {
    cursor = 0;
    return exports.useMood(resting, input, sheet);
  }
  assert.equal(render()[0], "happy");
  advance(999);
  assert.equal(render()[0], "happy");
  advance(1);
  const [idle, reactToPat] = render();
  assert.equal(idle, "idle");
  reactToPat("happy");
  assert.equal(render()[0], "happy");
  advance(99);
  assert.equal(render()[0], "happy");
  advance(1);
  assert.equal(render()[0], "idle");
  reactToPat("happy");
  assert.equal(render("running")[0], "running");
  advance(0);
  assert.equal(render()[0], "idle");
});

test("sleepPhase and dreamingStage drive drowsy, sleeping, dreaming, reading and writing pet states", () => {
  assert.equal(resolveChatPetState("idle", { sleepPhase: "drowsy" }, now), "drowsy");
  // Active typing or running overrides drowsy wind-down until bedtime.
  assert.equal(resolveChatPetState("running", { sleepPhase: "drowsy" }, now), "running");
  // Sleeping overrides idle and queued waiting states with stage-aware animations.
  assert.equal(resolveChatPetState("waiting", { sleepPhase: "sleeping", dreamingStage: null }, now), "sleeping");
  assert.equal(resolveChatPetState("idle", { sleepPhase: "sleeping", dreamingStage: "day_review" }, now), "dreaming");
  assert.equal(resolveChatPetState("idle", { sleepPhase: "sleeping", dreamingStage: "memory_consolidation" }, now), "writing");
  assert.equal(resolveChatPetState("idle", { sleepPhase: "sleeping", dreamingStage: "web_research" }, now), "reading");
  assert.equal(resolveChatPetState("idle", { sleepPhase: "sleeping", dreamingStage: "dataset_curation" }, now), "dreaming");
  // An explicit live sleep expression (e.g. startled on early wake) still takes priority.
  assert.equal(
    resolveChatPetState("idle", { expression: expression("startled", "sleep"), sleepPhase: "awake" }, now),
    "startled",
  );
});
