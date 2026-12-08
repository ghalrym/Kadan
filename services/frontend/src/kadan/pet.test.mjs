import assert from "node:assert/strict";
import { test } from "node:test";
import { ROWS, resolvePetState, petSleepIndicator, sheetRows, agentHue, cellPosition, cycleLength, lookAngle, lookCell } from "./pet.ts";

test("animation rows follow the Codex atlas contract", () => {
  assert.deepEqual(
    Object.entries(ROWS).filter(([, { row }]) => row < 9).map(([state, { row, durations }]) => [state, row, durations.length]),
    [
      ["idle", 0, 6],
      ["running-right", 1, 8],
      ["running-left", 2, 8],
      ["waving", 3, 4],
      ["jumping", 4, 5],
      ["failed", 5, 8],
      ["waiting", 6, 6],
      ["running", 7, 6],
      ["review", 8, 6],
    ],
  );
  assert.equal(cycleLength("idle"), 1100);
  assert.equal(cycleLength("waving"), 700);
});

test("look angles run clockwise from 12 o'clock across rows 9 and 10", () => {
  assert.equal(lookAngle(0, -1), 0);
  assert.equal(lookAngle(1, 0), 90);
  assert.equal(lookAngle(0, 1), 180);
  assert.equal(lookAngle(-1, 0), 270);
  assert.deepEqual(lookCell(0), { row: 9, column: 0 });
  assert.deepEqual(lookCell(157.5), { row: 9, column: 7 });
  assert.deepEqual(lookCell(180), { row: 10, column: 0 });
  assert.deepEqual(lookCell(337.5), { row: 10, column: 7 });
  assert.deepEqual(lookCell(355), { row: 9, column: 0 });
});

test("cell positions address the atlas corners", () => {
  assert.equal(cellPosition(0, 0, 2), "0% 0%");
  assert.equal(cellPosition(10, 7, 2), "100% 100%");
  assert.equal(cellPosition(8, 7, 1), "100% 100%");
});

test("agent hues are bounded integers and distinguish different keys", () => {
  const research = agentHue("research");
  const writer = agentHue("writer");
  const empty = agentHue("");
  for (const hue of [research, writer, empty]) {
    assert.ok(Number.isInteger(hue) && hue >= 0 && hue < 360);
  }
  assert.notEqual(research, writer);
});

test("expressive rows and legacy fallbacks cover the full sheet", () => {
  const fallbacks = {
    drowsy: "waiting", sleeping: "idle", dreaming: "idle", stretching: "idle",
    reading: "running", writing: "running", happy: "jumping", proud: "waving",
    excited: "jumping", laughing: "jumping", flirty: "waving", shy: "waiting",
    caring: "idle", confused: "review", startled: "waiting", smug: "waving",
    sad: "failed", annoyed: "waiting",
  };
  assert.deepEqual([1, 2, 3].map(sheetRows), [9, 11, 29]);
  assert.equal(Object.keys(ROWS).length, 27);
  Object.entries(fallbacks).forEach(([state, fallback], index) => {
    assert.equal(ROWS[state].row, 11 + index);
    assert.equal(ROWS[state].durations.length, state === "startled" ? 5 : 6);
    for (const version of [1, 2]) {
      assert.equal(resolvePetState(state, version), fallback);
      assert.equal(petSleepIndicator(state, version), ["sleeping", "dreaming"].includes(state));
    }
    assert.equal(resolvePetState(state, 3), state);
    assert.equal(petSleepIndicator(state, 3), false);
  });
  const { row, column } = lookCell(180);
  assert.equal(cellPosition(row, column, 3), `0% ${10 / 28 * 100}%`);
  assert.equal(cellPosition(28, 7, 3), "100% 100%");
});
