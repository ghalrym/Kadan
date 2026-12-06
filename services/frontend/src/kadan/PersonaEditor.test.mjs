import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const source = ts.transpileModule(
  readFileSync(new URL("./PersonaEditor.tsx", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } },
).outputText;
const plain = value => JSON.parse(JSON.stringify(value));
const settle = () => new Promise(resolve => setImmediate(resolve));

async function openEditor(routes) {
  const slots = [], effects = [], requests = [];
  let cursor = 0, tree;
  const react = {
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === "function" ? initial() : initial;
      return [slots[index], value => {
        slots[index] = typeof value === "function" ? value(slots[index]) : value;
      }];
    },
    useRef(initial) {
      const index = cursor++;
      return slots[index] ??= { current: initial };
    },
    useEffect(effect, dependencies) {
      const index = cursor++;
      const previous = slots[index];
      if (!dependencies || !previous || dependencies.some((value, i) => value !== previous.dependencies[i])) {
        const slot = slots[index] = { dependencies };
        effects.push(() => { previous?.cleanup?.(); slot.cleanup = effect(); });
      }
    },
  };
  // useAction from the server pages, kept to its contract: one run at a time, errors kept.
  const action = { busy: false, error: "" };
  const respond = (method, path, body) => {
    requests.push({ method, path, body });
    const next = routes[`${method} ${path}`]?.shift();
    if (next instanceof Error) return Promise.reject(next);
    return Promise.resolve(next);
  };
  const jsx = (type, props) => ({ type, props });
  const modules = {
    react,
    "react/jsx-runtime": { jsx, jsxs: jsx },
    "./Markdown": { default: "Markdown" },
    "lucide-react": { Pencil: "Pencil" },
    "./ProblemMessage": { default: "ProblemMessage" },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./ui": { Notice: "Notice", Loading: "Loading", Button: "Button" },
    "../server/api": {
      kadanPath: key => `/kadan/${key}`,
      storagePath: key => `/tsuchi/${key}`,
      formatWhen: () => "today",
      getJson: path => respond("GET", path),
      sendJson: (path, method, body) => respond(method, path, body),
      useAction: () => ({
        ...action,
        setError: value => { action.error = value; },
        async run(work) {
          action.busy = true;
          action.error = "";
          try { return await work(); } catch (error) { action.error = error; } finally { action.busy = false; }
        },
      }),
    },
  };
  const exports = {};
  runInNewContext(source, {
    exports, AbortController,
    require: name => { assert.ok(name in modules, name); return modules[name]; },
  });
  async function render() {
    for (let i = 0; i < 3; i++) {
      cursor = 0;
      tree = exports.default({ agentKey: "mi", agentName: "Mi" });
      effects.splice(0).forEach(effect => effect());
      await settle();
    }
  }
  function elements(node = tree) {
    if (!node || typeof node !== "object") return [];
    return [node, ...[node.props?.children, node.props?.actions].flat(Infinity).flatMap(child => elements(child ?? null))];
  }
  await render();
  return {
    render, requests, elements, action,
    find: predicate => elements().find(predicate),
    button: label => elements().find(node => node.type === "Button" && [node.props.children].flat().includes(label)),
    edit: async () => {
      const button = elements().find(node => node.type === "Button" && [node.props.children].flat().some(child => child === "Edit" || child === "Write it yourself"));
      button.props.onClick();
      await render();
    },
    textarea: () => elements().find(node => node.type === "textarea"),
  };
}

const persona = (version, markdown) => ({ id: "p1", title: "Mi", markdown, version });
const versions = (...rows) => rows.map(([version, markdown]) => ({ version, created_at: "", snapshot: persona(version, markdown) }));

test("shows Personality as formatted text, and Edit opens a plain text box with Save", async () => {
  const view = await openEditor({
    "GET /kadan/mi/persona": [persona(2, "Calm and brief.")],
    "GET /tsuchi/mi/resources/p1/versions": [versions([2, "Calm and brief."])],
  });
  const label = view.find(node => node.props?.className === "persona-label");
  assert.equal(label.props.children[0], "Personality");
  assert.deepEqual(plain(label.props.children[1].props.children), ["How ", "Mi", " acts and talks."]);
  assert.equal(view.textarea(), undefined);
  assert.equal(view.find(node => node.type === "Markdown").props.children, "Calm and brief.");
  await view.edit();
  assert.equal(view.textarea().props.value, "Calm and brief.");
  assert.equal(view.button("Save").props.disabled, true);
  assert.equal(view.elements().some(node => ["Write", "Preview"].some(word => [node.props?.children].flat().includes(word))), false);
  assert.equal(view.find(node => node.type === "details"), undefined);
});

test("saving sends the text with the loaded version and says Saved.", async () => {
  const view = await openEditor({
    "GET /kadan/mi/persona": [persona(2, "Calm."), persona(3, "Warm.")],
    "GET /tsuchi/mi/resources/p1/versions": [versions([2, "Calm."]), versions([3, "Warm."], [2, "Calm."])],
    "PUT /kadan/mi/persona": [persona(3, "Warm.")],
  });
  await view.edit();
  view.textarea().props.onChange({ target: { value: "Warm." } });
  await view.render();
  assert.equal(view.button("Undo changes").type, "Button");
  await view.button("Save").props.onClick();
  await view.render();
  assert.deepEqual(plain(view.requests.find(request => request.method === "PUT").body), { markdown: "Warm.", expected_version: 2 });
  assert.equal(view.find(node => node.type === "Notice").props.children, "Saved.");
  // Saving returns to the formatted personality.
  assert.equal(view.textarea(), undefined);
  assert.equal(view.find(node => node.type === "Markdown").props.children, "Warm.");
  assert.equal(view.button("Undo changes"), undefined);
});

test("a save that loses to a change made elsewhere reloads quietly, keeps the draft, and Try again saves on top", async () => {
  const view = await openEditor({
    "GET /kadan/mi/persona": [persona(1, "Original"), persona(2, "Changed elsewhere"), persona(3, "My draft")],
    "GET /tsuchi/mi/resources/p1/versions": [versions([1, "Original"]), versions([2, "b"], [1, "a"]), versions([3, "c"])],
    "PUT /kadan/mi/persona": [new Error("Version conflict"), persona(3, "My draft")],
  });
  await view.edit();
  view.textarea().props.onChange({ target: { value: "My draft" } });
  await view.render();
  await view.button("Save").props.onClick();
  await view.render();
  assert.equal(view.textarea().props.value, "My draft");
  const problem = view.elements().filter(node => node.type === "ProblemMessage").map(node => node.props.error).find(Boolean);
  assert.equal(problem.cause.message, "Version conflict");
  assert.equal(view.elements().some(node => [node.props?.children].flat().includes("Load latest for comparison")), false);
  await problem.retry();
  const puts = view.requests.filter(request => request.method === "PUT");
  assert.deepEqual(plain(puts.at(-1).body), { markdown: "My draft", expected_version: 2 });
});

test("earlier versions sit in a collapsed list and Restore brings one back", async () => {
  const view = await openEditor({
    "GET /kadan/mi/persona": [persona(3, "Now"), persona(4, "Before")],
    "GET /tsuchi/mi/resources/p1/versions": [versions([2, "Before"], [3, "Now"]), versions([4, "Before"])],
    "POST /tsuchi/mi/resources/p1/versions/2/restore": [{}],
  });
  const details = view.find(node => node.type === "details");
  assert.equal(details.props.open, undefined);
  assert.equal(view.elements(details).find(node => node.type === "summary").props.children, "Earlier versions");
  const restore = view.elements(details).filter(node => node.type === "Button" && node.props.children === "Restore");
  assert.equal(restore.length, 1);
  await restore[0].props.onClick();
  await view.render();
  assert.deepEqual(plain(view.requests.find(request => request.method === "POST").body), { expected_version: 3 });
  assert.equal(view.find(node => node.type === "Notice").props.children, "Restored version 2.");
  assert.equal(view.find(node => node.type === "Markdown" && node.props.children === "Before").type, "Markdown");
});

test("a personality the agent is still filling in shows a plain note instead of its instructions", async () => {
  const template = "# Identity\n- **Name:** TODO (ask the user)\n\n# Onboarding (remove this section)\n- ask questions";
  const view = await openEditor({
    "GET /kadan/mi/persona": [persona(1, template)],
    "GET /tsuchi/mi/resources/p1/versions": [versions([1, template])],
  });
  assert.equal(view.textarea(), undefined);
  assert.equal(view.find(node => node.type === "Markdown"), undefined);
  assert.ok(view.find(node => node.props?.className === "persona-settling"));
  await view.edit();
  assert.equal(view.textarea().props.value, template);
});
