import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { beforeEach, test } from "node:test";
import ts from "typescript";

// Exercise handlers with local hooks and a mocked save, without mounting a UI.
const hooksUrl = `data:text/javascript,${encodeURIComponent(`
  export const slots = [];
  export const cleanups = [];
  let index = 0;
  export function render() { index = 0; }
  export function reset() { slots.length = 0; cleanups.length = 0; index = 0; }
  export function useState(initial) {
    const slot = index++;
    if (!(slot in slots)) slots[slot] = initial;
    return [slots[slot], value => { slots[slot] = typeof value === 'function' ? value(slots[slot]) : value; }];
  }
  export function useRef(current) {
    const slot = index++;
    if (!(slot in slots)) slots[slot] = { current };
    return slots[slot];
  }
  export function useEffect(effect, deps) {
    const slot = index++;
    const previous = slots[slot];
    if (!previous || deps.some((value, i) => value !== previous[i])) { slots[slot] = deps; cleanups.push(effect()); }
  }
`)}`;
const saveUrl = `data:text/javascript,${encodeURIComponent(`
  export const calls = [];
  export const replies = [];
  export const saveAgentName = (...args) => { calls.push(args); return replies.shift()(); };
`)}`;
const stub = (source) => `data:text/javascript,${encodeURIComponent(source)}`;
const componentUrl = new URL("./RenameAgent.tsx", import.meta.url).href;
const mocks = {
  react: hooksUrl,
  "./agentSettings": saveUrl,
  "./ProblemMessage": stub("export default 'ProblemMessage';"),
  "./problem": stub("export const retryable = (cause, retry) => ({ cause, retry });"),
  "./ui": stub("export const Button = 'Button';"),
};
const loader = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL === componentUrl && mocks[specifier]) return { url: mocks[specifier], shortCircuit: true };
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url !== componentUrl) return nextLoad(url, context);
    const { outputText } = ts.transpileModule(readFileSync(new URL(url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
    });
    return { format: "module", source: outputText, shortCircuit: true };
  },
});
const hooks = await import(hooksUrl);
const { calls, replies } = await import(saveUrl);
const { default: RenameAgent } = await import(componentUrl);
loader.deregister();

let agent;
let updates;
function render() {
  hooks.render();
  return RenameAgent({ agent, onUpdated: saved => { updates.push(saved); agent = saved; } });
}
function nodes(node, type) {
  if (!node || typeof node !== "object") return [];
  return [...(node.type === type ? [node] : []),
    ...[node.props?.children].flat(Infinity).flatMap(child => nodes(child, type))];
}
// Effects run inside a render here, so read the field after a second one.
const input = () => { render(); return nodes(render(), "input")[0]; };
const button = () => nodes(render(), "Button")[0];
const problem = () => nodes(render(), "ProblemMessage")[0];
function draft(name) { input().props.onChange({ target: { value: name } }); }
function save() { return nodes(render(), "form")[0].props.onSubmit({ preventDefault() {} }); }
beforeEach(() => {
  hooks.reset();
  calls.length = replies.length = 0;
  agent = { key: "ember", name: "Old", created_at: "2026-01-01T00:00:00Z" };
  updates = [];
});

test("shows one Name field with no permanent key, and Save appears once the name changes", () => {
  const tree = render();
  assert.equal(nodes(tree, "input").length, 1);
  assert.equal(nodes(tree, "label")[0].props.children[0], "Name");
  assert.equal(button(), undefined);
  draft("New");
  assert.equal(button().props.children, "Save");
  assert.equal(button().props.disabled, false);
});

test("save sends the trimmed name and hands back the saved agent", async () => {
  draft("  Ember  ");
  assert.equal(button().props.disabled, false);
  const saved = { ...agent, name: "Ember" };
  replies.push(() => Promise.resolve({ agent: saved }));
  await save();
  assert.equal(calls.length, 1);
  assert.equal(calls[0][0].name, "Old");
  assert.equal(calls[0][1], "Ember");
  assert.deepEqual(updates, [saved]);
  assert.equal(problem().props.error, "");
});

test("a blank or unchanged name cannot be saved", async () => {
  draft("   ");
  await save();
  draft("Old");
  await save();
  assert.deepEqual(calls, []);
  assert.equal(button(), undefined);
});

test("a name changed elsewhere loads quietly and keeps what was typed, ready to try again", async () => {
  draft("My choice");
  const failure = new Error("Agent name changed");
  replies.push(() => Promise.resolve({ agent: { ...agent, name: "Concurrent choice" }, error: failure }));
  await save();
  assert.equal(input().props.value, "My choice");
  assert.equal(problem().props.error.cause, failure);
  assert.equal(button().props.disabled, false);
  replies.push(() => Promise.resolve({ agent: { ...agent, name: "My choice" } }));
  await problem().props.error.retry();
  assert.equal(calls.at(-1)[0].name, "Concurrent choice");
  assert.equal(calls.at(-1)[1], "My choice");
  assert.equal(agent.name, "My choice");
});

test("a new saved name replaces the field only while nothing was typed", () => {
  render();
  agent = { ...agent, name: "Renamed by chat" };
  assert.equal(input().props.value, "Renamed by chat");
  draft("Typed");
  agent = { ...agent, name: "Again" };
  assert.equal(input().props.value, "Typed");
});

test("an in-flight save cannot submit twice and ignores completion after unmount", async () => {
  draft("Ember");
  let finish;
  replies.push(() => new Promise(resolve => { finish = resolve; }));
  const saving = save();
  await save();
  assert.equal(calls.length, 1);
  assert.equal(button().props.busy, true);
  for (const cleanup of hooks.cleanups) cleanup?.();
  finish({ agent: { ...agent, name: "Ember" } });
  await saving;
  assert.deepEqual(updates, []);
});
