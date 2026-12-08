import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import React, { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import ts from "typescript";

function loadTs(relPath, mocks = {}) {
  const exports = {};
  const module = { exports };
  const source = readFileSync(new URL(relPath, import.meta.url), "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      jsx: ts.JsxEmit.React,
      esModuleInterop: true,
    },
  });
  runInNewContext(outputText, {
    React,
    exports,
    module,
    require: (id) => {
      if (id in mocks) return mocks[id];
      throw new Error(`Unexpected import: ${id}`);
    },
  });
  return module.exports;
}

const mentionsMod = loadTs("./mentions.ts");
const { default: Markdown } = loadTs("./Markdown.tsx", {
  react: React,
  "react-markdown": { __esModule: true, default: ReactMarkdown },
  "remark-gfm": { __esModule: true, default: remarkGfm },
  "./mentions": mentionsMod,
});

const render = (text, mentions) =>
  renderToStaticMarkup(createElement(Markdown, { mentions }, text));

test("an agent reply with a table directly under its intro renders wrapped in markdown-table", () => {
  const html = render([
    "All nine sprite animations (rows are zero-based):",
    "| Animation | Atlas row | Frames / cycle |",
    "|---|---|---|",
    "| `idle` | 0 | 6 frames, 1,100ms |",
    "| `running-right` | 1 | 8 frames, 1,060ms |",
  ].join("\n"));
  assert.match(html, /<p>All nine sprite animations \(rows are zero-based\):<\/p>/);
  assert.match(html, /<div class="markdown-table"><table>/);
  assert.match(html, /<th>Animation<\/th>/);
  assert.match(html, /<td><code>running-right<\/code><\/td>/);
  assert.doesNotMatch(html, /\|---/);
});

test("task lists, strikethrough, external links, work links, and image placeholders render via Markdown", () => {
  const html = render(
    "- [x] done\n- [ ] todo\n\n~~old~~ see https://example.com and [thread](#work/123) ![diagram](https://img.test/a.png)",
  );
  assert.match(html, /type="checkbox"/);
  assert.match(html, /<del>old<\/del>/);
  assert.match(html, /<a href="https:\/\/example\.com" target="_blank" rel="noreferrer">/);
  assert.match(html, /<a href="#work\/123">thread<\/a>/);
  assert.match(html, /<span class="field-hint">\[Image: diagram\]<\/span>/);
});

test("known @handles become highlighted mentions outside code, unknown ones stay plain", () => {
  const html = render(
    "Hey @Dot and @nobody, ask @kadan. Not `@dot` or [@dot](https://x.test) or me@dot.com",
    new Set(["dot", "kadan"]),
  );
  assert.match(html, /Hey <span class="mention">@Dot<\/span> and @nobody, ask <span class="mention">@kadan<\/span>\./);
  assert.match(html, /<code>@dot<\/code>/);
  assert.match(html, /<a href="https:\/\/x\.test" target="_blank" rel="noreferrer">@dot<\/a>/);
  assert.doesNotMatch(html, /me<span/);
});
