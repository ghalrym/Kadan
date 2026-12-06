import assert from "node:assert/strict";
import { test } from "node:test";
import {
  fileKind, folderTrail, formatSize, isFlat, itemMeta, itemPlace, moveTargets, recentItems,
  spaceEmptyText, spaceHeading, subtreeOf, trashRows, visibleItems,
} from "./spaceItems.ts";

const item = (id, type, extra = {}) => ({
  id, type, title: id, parent_id: null, pinned: false, filename: null, media_type: null,
  size_bytes: null, version: 1, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z",
  deleted_at: null, ...extra,
});
const items = [
  item("docs", "folder"),
  item("inner", "folder", { parent_id: "docs" }),
  item("plan", "page", { updated_at: "2026-01-05T00:00:00Z", pinned: true }),
  item("deck", "slides", { parent_id: "docs", updated_at: "2026-01-04T00:00:00Z" }),
  item("photo", "image", { parent_id: "inner", filename: "beach.png", updated_at: "2026-01-03T00:00:00Z" }),
];
const ids = (rows) => rows.map((row) => row.id);

test("Everything browses one folder level with folders first", () => {
  assert.deepEqual(ids(visibleItems(items, "items", "all", "", null)), ["docs", "plan"]);
  assert.deepEqual(ids(visibleItems(items, "items", "all", "", "docs")), ["inner", "deck"]);
  assert.equal(isFlat("items", "all", " "), false);
});

test("a type filter, Pinned and search list matches from every folder", () => {
  assert.deepEqual(ids(visibleItems(items, "items", "image", "", "docs")), ["photo"]);
  assert.deepEqual(ids(visibleItems(items, "pinned", "image", "", "docs")), ["plan"]);
  assert.deepEqual(ids(visibleItems(items, "items", "all", "BEACH", null)), ["photo"]);
  assert.equal(isFlat("items", "image", ""), true);
  assert.equal(isFlat("pinned", "all", ""), true);
  assert.deepEqual(ids(trashRows([item("a", "page"), item("b", "file", { filename: "b.pdf" })], "pdf")), ["b"]);
});

test("the heading and empty line always match what is listed", () => {
  const folder = items[0];
  assert.equal(spaceHeading("items", "all", "", null), "Your items");
  assert.equal(spaceHeading("items", "all", "", folder), "docs");
  assert.equal(spaceHeading("items", "image", "", folder), "All images");
  assert.equal(spaceHeading("items", "image", "sea", folder), "Search results");
  assert.equal(spaceHeading("pinned", "all", "sea", null), "Pinned");
  assert.equal(spaceHeading("trash", "all", "", folder), "Trash");
  assert.equal(spaceEmptyText("items", "image", "", folder), "No images yet.");
  assert.equal(spaceEmptyText("items", "all", " sea ", folder), 'Nothing matches "sea".');
  assert.equal(spaceEmptyText("items", "all", "", folder), "This folder is empty.");
  assert.equal(spaceEmptyText("trash", "all", "", null), "Trash is empty.");
  assert.equal(spaceEmptyText("pinned", "all", "", null), "Pin items to keep them here.");
});

test("breadcrumbs follow parents and moves never target the item's own subtree", () => {
  assert.deepEqual(ids(folderTrail(items, "inner")), ["docs", "inner"]);
  assert.deepEqual(folderTrail(items, null), []);
  assert.deepEqual(ids(moveTargets(items, items[0])), []);
  assert.deepEqual(ids(moveTargets(items, items[4])), ["docs", "inner"]);
});

test("a subtree lists parents before children", () => {
  assert.deepEqual(ids(subtreeOf(items, items[0])), ["docs", "inner", "deck", "photo"]);
  assert.deepEqual(ids(subtreeOf(items, items[2])), ["plan"]);
});

test("recents skip folders and labels stay compact", () => {
  assert.deepEqual(ids(recentItems(items, 2)), ["plan", "deck"]);
  assert.equal(formatSize(51814), "51 KB");
  assert.equal(formatSize(2348810), "2.2 MB");
  assert.equal(formatSize(900), "900 B");
  const now = new Date("2026-01-05T15:00:00");
  assert.match(itemMeta(item("x", "file", { size_bytes: 2048, updated_at: "2026-01-04T10:00:00" }), now), /^Edited yesterday · 2.0 KB$/);
  assert.match(itemMeta(item("x", "page", { updated_at: "2026-01-04T10:00:00" }), now, "docs"), /^In docs · Edited yesterday$/);
  assert.equal(itemMeta(item("f", "folder", { size_bytes: 10 }), now).includes("·"), false);
  assert.equal(itemPlace(items, items[4]), "inner");
  assert.equal(itemPlace(items, items[2]), "Your items");
});

test("file types read as plain words", () => {
  assert.equal(fileKind({ media_type: "application/pdf", filename: "a.pdf" }), "PDF document");
  assert.equal(fileKind({ media_type: "application/octet-stream", filename: "Report.DOCX" }), "Word document");
  assert.equal(fileKind({ media_type: "image/jpeg", filename: null }), "JPG image");
  assert.equal(fileKind({ media_type: "image/svg+xml", filename: null }), "SVG image");
  assert.equal(fileKind({ media_type: "audio/mpeg; codecs=x", filename: null }), "Audio");
  assert.equal(fileKind({ media_type: null, filename: "notes" }), "File");
});
