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
    slice(start = 0, end = 4) {
      return {
        async arrayBuffer() {
          if (start === 0 && end <= 4) return header.buffer;
          return new Uint8Array(0).buffer;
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

test("ChatGptImportDialog opens with a .zip file input and hides checkboxes until a zip is chosen", () => {
  const view = open();
  const dialog = view.find(node => node.type === "Dialog");
  assert.equal(dialog.props.title, "Import from ChatGPT");
  const input = view.find(node => node.type === "input" && node.props.type === "file");
  assert.ok(input);
  assert.match(input.props.accept, /\.zip/);
  assert.equal(view.elements().filter(node => node.type === "input" && node.props.type === "checkbox").length, 0);
  const submit = view.find(node => node.type === "Button" && node.props.type === "submit");
  assert.equal(submit.props.disabled, true);
});

test("ChatGptImportDialog shows the 5 checkboxes after choosing a .zip and passes selected categories on submit", async () => {
  const started = [];
  const view = open({ onStartImport: req => started.push(req) });
  const input = view.find(node => node.type === "input" && node.props.type === "file");
  const zip = makeFakeZip("ChatGPT Data Export.zip", 10_485_760, true);
  input.props.onChange({ target: { files: [zip], value: "C:\\fakepath\\ChatGPT Data Export.zip" } });
  await new Promise(resolve => setImmediate(resolve));
  view.render();

  assert.equal(view.find(node => node.type === "ProblemMessage").props.error, "");
  const checkboxes = view.elements().filter(node => node.type === "input" && node.props.type === "checkbox");
  assert.equal(checkboxes.length, 5);
  assert.deepEqual(
    view.elements().filter(node => node.type === "strong").map(view.text),
    [
      "ChatGPT Data Export.zip",
      "Dot Chat",
      "Regular Chat",
      "Space",
      "Images & library files",
      "Sites",
    ],
  );
  assert.ok(
    view.elements().some(
      node => node.props?.className === "field-hint"
        && /spaces, pages, and slide decks.*Kadan Space/i.test(view.text(node)),
    ),
  );
  // Uncheck Sites (index 4) before submitting.
  checkboxes[4].props.onChange();
  view.render();

  const submit = view.find(node => node.type === "Button" && node.props.type === "submit");
  assert.equal(submit.props.disabled, false);

  const form = view.find(node => node.type === "form");
  form.props.onSubmit({ preventDefault() {} });
  assert.equal(started.length, 1);
  assert.equal(started[0].selection.name, "ChatGPT Data Export.zip");
  assert.deepEqual(started[0].categories, ["dot_chat", "regular_chat", "spaces_pages", "images_library"]);
});

test("ChatGptImportDialog disables Start import when all 5 checkboxes are unchecked", async () => {
  const view = open();
  const input = view.find(node => node.type === "input" && node.props.type === "file");
  input.props.onChange({ target: { files: [makeFakeZip()], value: "" } });
  await new Promise(resolve => setImmediate(resolve));
  view.render();

  for (let i = 0; i < 5; i += 1) {
    const checkboxes = view.elements().filter(node => node.type === "input" && node.props.type === "checkbox");
    checkboxes[i].props.onChange();
    view.render();
  }
  const submit = view.find(node => node.type === "Button" && node.props.type === "submit");
  assert.equal(submit.props.disabled, true);
  assert.equal(view.find(node => node.type === "Notice").props.tone, "warning");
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
