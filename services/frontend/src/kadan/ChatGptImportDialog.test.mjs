import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";
import * as chatgptImport from "./chatgptImport.ts";

const source = ts.transpileModule(
  readFileSync(new URL("./ChatGptImportDialog.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;

function makeFakeZip(name = "ChatGPT Data Export.zip", size = 10_485_760, valid = true) {
  const header = valid ? new Uint8Array([0x50, 0x4b, 0x03, 0x04]) : new Uint8Array([0x7b, 0x22, 0x7d, 0x0a]);
  return {
    name,
    size,
    slice() {
      return {
        async arrayBuffer() {
          return header.buffer;
        },
      };
    },
  };
}

function open(props = {}) {
  const slots = [];
  let cursor = 0, tree;
  const react = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === "function" ? initial() : initial;
      return [slots[index], value => { slots[index] = typeof value === "function" ? value(slots[index]) : value; }];
    },
    useRef(initial) {
      const index = cursor++;
      return slots[index] ??= { current: initial };
    },
  };
  const jsx = (type, p) => (typeof type === "function" ? type(p) : { type, props: p });
  const modules = {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "lucide-react": { FileArchive: "FileArchive", Upload: "Upload", X: "X" },
    "./chatgptImport": chatgptImport,
    "./Dialog": { default: "Dialog" },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./ui": { Button: "Button", Notice: "Notice" },
  };
  const exports = {};
  runInNewContext(source, { exports, require: name => { assert.ok(name in modules, name); return modules[name]; } });
  const renderProps = { agentName: "Mi", onClose() {}, ...props };
  function render() {
    cursor = 0;
    tree = exports.default(renderProps);
  }
  function elements(node = tree) {
    if (!node || typeof node !== "object") return [];
    return [node, ...[node.props?.children].flat(Infinity).flatMap(child => elements(child ?? null))];
  }
  const text = node => [node?.props?.children].flat(Infinity).filter(part => typeof part === "string").join("");
  render();
  return {
    render,
    elements,
    find: predicate => elements().find(predicate),
    text,
  };
}

test("ChatGptImportDialog opens with a .zip file input and Start import disabled until a zip is chosen", () => {
  const view = open();
  const dialog = view.find(node => node.type === "Dialog");
  assert.equal(dialog.props.title, "Import from ChatGPT");
  const input = view.find(node => node.type === "input" && node.props.type === "file");
  assert.ok(input);
  assert.match(input.props.accept, /\.zip/);
  const submit = view.find(node => node.type === "Button" && node.props.type === "submit");
  assert.equal(submit.props.disabled, true);
});

test("ChatGptImportDialog validates a selected .zip file and enables Start import", async () => {
  const started = [];
  const view = open({ onStartImport: sel => started.push(sel) });
  const input = view.find(node => node.type === "input" && node.props.type === "file");
  const zip = makeFakeZip("ChatGPT Data Export.zip", 10_485_760, true);
  input.props.onChange({ target: { files: [zip], value: "C:\\fakepath\\ChatGPT Data Export.zip" } });
  await new Promise(resolve => setImmediate(resolve));
  view.render();

  assert.equal(view.find(node => node.type === "ProblemMessage").props.error, "");
  assert.ok(view.elements().some(node => node.type === "strong" && view.text(node) === "ChatGPT Data Export.zip"));
  const submit = view.find(node => node.type === "Button" && node.props.type === "submit");
  assert.equal(submit.props.disabled, false);

  const form = view.find(node => node.type === "form");
  form.props.onSubmit({ preventDefault() {} });
  assert.equal(started.length, 1);
  assert.equal(started[0].name, "ChatGPT Data Export.zip");
});

test("ChatGptImportDialog shows a plain problem when a non-zip file is dropped", async () => {
  const view = open();
  const dropzone = view.find(node => node.props?.className?.includes("chatgpt-import-drop"));
  dropzone.props.onDrop({
    preventDefault() {},
    dataTransfer: { files: [makeFakeZip("conversations.json", 1200, false)] },
  });
  await new Promise(resolve => setImmediate(resolve));
  view.render();

  const problem = view.find(node => node.type === "ProblemMessage");
  assert.equal(problem.props.error.message, chatgptImport.NOT_A_CHATGPT_ZIP);
  const submit = view.find(node => node.type === "Button" && node.props.type === "submit");
  assert.equal(submit.props.disabled, true);
});
