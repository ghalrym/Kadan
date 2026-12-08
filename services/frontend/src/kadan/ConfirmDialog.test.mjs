import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const transpiledCache = new Map();

function load(file, modules = {}) {
  let source = transpiledCache.get(file);
  if (source === undefined) {
    source = ts.transpileModule(readFileSync(new URL(file, import.meta.url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022 },
    }).outputText;
    transpiledCache.set(file, source);
  }
  const exports = {};
  runInNewContext(source, { exports, require: name => { assert.ok(name in modules, name); return modules[name]; } });
  return exports;
}

const labels = load("./confirmLabels.ts");

function openDialog(props = {}) {
  const slots = [], effects = [];
  let cursor = 0, tree, closed = 0, shown = 0;
  const react = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = initial;
      return [slots[index], value => {
        slots[index] = typeof value === "function" ? value(slots[index]) : value;
      }];
    },
    useRef(initial) {
      const index = cursor++;
      return slots[index] ??= { current: initial };
    },
    useId() {
      cursor++;
      return ":r1:";
    },
    useEffect(effect, dependencies) {
      const index = cursor++;
      if (!slots[index]) {
        slots[index] = { dependencies };
        effects.push(effect);
      }
    },
  };
  const jsx = (type, props) => ({ type, props });
  const { default: Dialog } = load("./Dialog.tsx", { react, "react/jsx-runtime": { jsx, jsxs: jsx }, "lucide-react": { X: "X" } });
  const { default: ConfirmDialog } = load("./ConfirmDialog.tsx", {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "./Dialog": { default: Dialog },
    "./confirmLabels": labels,
    "./ProblemMessage": { default: function ProblemMessage() {} },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
  });
  const allProps = {
    title: 'Remove "Kadan"?',
    message: "Its tasks are deleted from Kadan.",
    confirm: "Remove",
    onConfirm: async () => {},
    onClose: () => closed++,
    ...props,
  };
  function render() {
    cursor = 0;
    tree = ConfirmDialog(allProps);
    // The shared Dialog draws the popup itself; render through it.
    while (typeof tree.type === "function") tree = tree.type(tree.props);
    tree.props.ref.current = { showModal: () => shown++ };
    effects.splice(0).forEach(effect => effect());
  }
  function elements(node = tree) {
    if (!node || typeof node !== "object") return [];
    return [node, ...[node.props?.children, node.props?.actions, node.props?.action].flat(Infinity).flatMap(child => elements(child ?? null))];
  }
  render();
  return {
    render, elements,
    tree: () => tree,
    closed: () => closed,
    shown: () => shown,
    buttons: () => elements().filter(node => node.type === "button" && !node.props.className?.includes("dialog-close")),
    submit: () => elements().find(node => node.type === "form").props.onSubmit({ preventDefault() {}, stopPropagation() {} }),
  };
}

const settle = () => new Promise(resolve => setImmediate(resolve));

test("shows the title, one sentence, and Cancel next to the verb", () => {
  const view = openDialog();
  assert.equal(view.shown(), 1);
  const heading = view.elements().find(node => node.type === "h2");
  assert.equal(heading.props.children, 'Remove "Kadan"?');
  assert.equal(view.tree().props["aria-labelledby"], heading.props.id);
  assert.equal(view.elements().find(node => node.type === "p").props.children, "Its tasks are deleted from Kadan.");
  const [cancel, confirm] = view.buttons();
  assert.equal(cancel.props.children, "Cancel");
  assert.equal(cancel.props.autoFocus, true);
  assert.equal(confirm.props.children, "Remove");
  assert.equal(confirm.props.className, "button danger");
});

test("tone primary drops the danger style", () => {
  const view = openDialog({ tone: "primary", confirm: "Replace" });
  assert.equal(view.buttons()[1].props.className, "primary");
});

test("Cancel and Escape close without running the action", () => {
  let ran = 0;
  const view = openDialog({ onConfirm: async () => { ran++; } });
  view.buttons()[0].props.onClick();
  assert.equal(view.closed(), 1);
  let prevented = false, stopped = false;
  view.tree().props.onCancel({ preventDefault() { prevented = true; }, stopPropagation() { stopped = true; } });
  assert.equal(prevented, true);
  assert.equal(stopped, true);
  assert.equal(view.closed(), 2);
  assert.equal(ran, 0);
});

test("confirming shows the busy label, runs once, then closes", async () => {
  let finish, ran = 0;
  const view = openDialog({ onConfirm: () => { ran++; return new Promise(resolve => { finish = resolve; }); } });
  void view.submit();
  view.render();
  const [cancel, confirm] = view.buttons();
  assert.equal(confirm.props.children, "Removing…");
  assert.equal(confirm.props.disabled, true);
  assert.equal(cancel.props.disabled, true);
  view.tree().props.onCancel({ preventDefault() {}, stopPropagation() {} });
  void view.submit();
  assert.equal(view.closed(), 0);
  assert.equal(ran, 1);
  finish();
  await settle();
  assert.equal(view.closed(), 1);
});

test("a sync action closes the dialog", async () => {
  const view = openDialog({ onConfirm: () => {} });
  view.submit();
  await settle();
  assert.equal(view.closed(), 1);
});

test("a failed action keeps the dialog open with the problem", async () => {
  const failure = new Error("connection refused");
  const view = openDialog({ busyLabel: "Signing out…", onConfirm: async () => { throw failure; } });
  view.submit();
  await settle();
  view.render();
  assert.equal(view.closed(), 0);
  const problem = view.elements().find(node => node.type?.name === "ProblemMessage");
  assert.equal(problem.props.error, failure);
  assert.equal(view.buttons()[1].props.children, "Remove");
});

test("busy labels follow the action verb and never fall back to Working…", () => {
  assert.equal(labels.confirmBusyLabel("Delete"), "Deleting…");
  assert.equal(labels.confirmBusyLabel("Remove"), "Removing…");
  assert.equal(labels.confirmBusyLabel("Disconnect"), "Disconnecting…");
  assert.equal(labels.confirmBusyLabel("Discard"), "Discarding…");
  assert.equal(labels.confirmBusyLabel("Replace"), "Replacing…");
  assert.equal(labels.confirmBusyLabel("Move to Trash"), "Moving to Trash…");
  assert.equal(labels.confirmBusyLabel("Sign out"), "Signing out…");
  assert.equal(labels.busyLabel("Save persona"), "Saving persona…");
  assert.equal(labels.busyLabel("Connect"), "Connecting…");
  assert.equal(labels.busyLabel("Run Kadan here"), "Running Kadan here…");
  assert.equal(labels.busyLabel("Turn on"), "Turning on…");
  assert.equal(labels.busyLabel("Draw pet"), "Drawing pet…");
  assert.equal(labels.busyLabel("Try again"), "Trying again…");
});

test("a verb missing from the busy-label map keeps its own words", () => {
  assert.equal(labels.busyLabel("Approve"), "Approve…");
  assert.equal(labels.busyLabel("  Open Tailscale  "), "Open Tailscale…");
});

test("every dialog has a × in the corner that closes it, except while its action runs", async () => {
  let finish;
  const view = openDialog({ onConfirm: () => new Promise(resolve => { finish = resolve; }) });
  const close = () => view.elements().find(node => node.props?.className?.includes?.("dialog-close"));
  assert.equal(close().props["aria-label"], "Close");
  close().props.onClick();
  assert.equal(view.closed(), 1);
  void view.submit();
  view.render();
  assert.equal(close().props.disabled, true);
  finish();
  await settle();
});
