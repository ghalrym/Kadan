import assert from "node:assert/strict";
import { test } from "node:test";
import { ROWS } from "./pet.ts";
import { animationGroups, animationLabel, isConnectionHiccup, lookLabel, partLabel, playlist } from "./petLabels.ts";

test("playlists match what each sheet version can play", () => {
  assert.equal(playlist(1).length, 9);
  assert.equal(playlist(2).length, 9);
  assert.deepEqual([...playlist(3)].sort(), Object.keys(ROWS).sort());
  assert.deepEqual(animationGroups(3).map(group => group.label), ["Everyday", "Sleep and activity", "Feelings"]);
});

test("animation and look names are plain words", () => {
  assert.equal(animationLabel("review"), "Checking");
  assert.equal(animationLabel("running"), "Working");
  assert.equal(lookLabel(0), "up");
  assert.equal(lookLabel(22.5), "up, a little right");
  assert.equal(lookLabel(270), "left");
  assert.equal(lookLabel(337.5), "up, a little left");
  assert.equal(lookLabel(360), "up");
  for (let index = 0; index < 16; index++) assert.doesNotMatch(lookLabel(index * 22.5), /\d|°/);
});

test("parts to redraw have plain names without degrees", () => {
  assert.equal(partLabel("look-0"), "Looking right");
  assert.equal(partLabel("look-1"), "Looking left");
  assert.equal(partLabel("waving"), "Waving");
  assert.equal(partLabel("idle/0"), "Resting · pose 1");
  assert.equal(partLabel("look-1/2"), "Looking down and left · pose 3");
});

test("only lost connections count as hiccups", () => {
  for (const status of [0, 502, 503, 504]) assert.equal(isConnectionHiccup({ name: "ApiError", message: "x", status }), true);
  for (const status of [400, 401, 404, 409, 500]) assert.equal(isConnectionHiccup({ name: "ApiError", message: "x", status }), false);
  assert.equal(isConnectionHiccup(new TypeError("Failed to fetch")), true);
  assert.equal(isConnectionHiccup(new Error("Failed to fetch")), false);
  assert.equal(isConnectionHiccup(""), false);
});
