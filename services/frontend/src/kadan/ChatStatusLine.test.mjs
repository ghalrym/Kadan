import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const source = ts.transpileModule(readFileSync(new URL("./ChatStatusLine.tsx", import.meta.url), "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
}).outputText;

function line(props) {
  const jsx = (type, props) => ({ type, props });
  const modules = {
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "./agentRuns": {
      CHAT_FIX_LABEL: { "set-up": "Set up chat", "finish-setup": "Finish setup", "ai-models": "Open AI models", advanced: "Open Advanced" },
      CHAT_FIX_SECTION: { "set-up": "ai-models", "finish-setup": "ai-models", "ai-models": "ai-models", advanced: "advanced" },
    },
    "./ProblemMessage": { ProblemDetails: "ProblemDetails" },
  };
  const exports = {};
  runInNewContext(source, { exports, require: name => modules[name] });
  return exports.default(props);
}
const children = node => [node.props.children].flat(Infinity).filter(Boolean);

test("no status renders nothing", () => {
  assert.equal(line({ status: null }), null);
  assert.equal(line({ status: undefined }), null);
});

test("a status shows its words, a fix button that opens Settings, and service text under Details", () => {
  const opened = [];
  const tree = line({
    status: { text: "Dot needs your help to reply.", tone: "warn", detail: "worker crashed", fix: "set-up" },
    onFix: (section) => opened.push(section),
  });
  assert.equal(tree.props.role, "status");
  assert.match(tree.props.className, /composer-status chat-status warn/);
  const parts = children(tree);
  assert.equal(parts.find(node => node.type === "span" && node.props.children === "Dot needs your help to reply.").type, "span");
  const button = parts.find(node => node.type === "button");
  assert.equal(button.props.children, "Set up chat");
  button.props.onClick();
  assert.deepEqual(opened, ["ai-models"]);
  assert.equal(parts.find(node => node.type === "ProblemDetails").props.detail, "worker crashed");
});

test("a fix without a way to open it shows no button, and extra actions follow the words", () => {
  const tree = line({ status: { text: "Making your picture…", tone: "busy", fix: "advanced" }, action: "stop" });
  const parts = children(tree);
  assert.equal(parts.some(node => node.type === "button"), false);
  assert.ok(parts.includes("stop"));
});

test("a download status shows a real progress bar with how far it has got", () => {
  const tree = line({ onFix() {}, status: { text: "Dot can chat soon.", tone: "busy", fix: "progress", progress: { done: 4_200_000_000, total: 10_000_000_000 } } });
  const bar = children(tree).find(node => node?.props?.className === "chat-status-progress");
  const [progressEl, labelEl] = children(bar);
  assert.equal(progressEl.type, "progress");
  assert.equal(progressEl.props.value, 4_200_000_000);
  assert.equal(progressEl.props.max, 10_000_000_000);
  assert.equal(labelEl.props.children, "42% · 4.2\u00a0GB of 10\u00a0GB");
});
