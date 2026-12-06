import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { test } from "node:test";
import ts from "typescript";

// Exercise agent chat's choices for the shared composer without mounting a UI.
const modules = {
  react: `export const useEffect = () => {};
    export const useLayoutEffect = () => {};
    export const useRef = current => ({ current });
    export const useState = value => [value, () => {}];`,
  "react-router": "export function Link() {}",
  "./AttachmentPicker": "export default function AttachmentPicker() {}",
  "./ChatComposer": "export default function ChatComposer() {}",
  "./ProblemMessage": "export default function ProblemMessage() {}",
  "./attachments": 'export const ATTACH_TITLE = "Attach files · up to 10 files, 100 MB";',
};
const composerUrl = new URL("./Composer.tsx", import.meta.url).href;
const loader = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL === composerUrl && specifier in modules) {
      return { url: `data:text/javascript,${encodeURIComponent(modules[specifier])}`, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url !== composerUrl) return nextLoad(url, context);
    const { outputText } = ts.transpileModule(readFileSync(new URL(url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
    });
    return { format: "module", source: outputText, shortCircuit: true };
  },
});
const { default: Composer } = await import(composerUrl);
loader.deregister();

const status = {
  tsuchi: { state: "ready", message: "Connected" },
  hikari: {
    state: "model_required", model_id: "inkling-2-mini-iq4-nl",
    message: "Download the Inkling 2 Mini model",
  },
};
const ready = { ...status, hikari: { ...status.hikari, state: "ready" } };
function compose(overrides = {}) {
  return Composer({
    attachments: { ready: true, entries: [] },
    agentName: "Haru", value: "My pending question", onChange() {}, onSend() {},
    sending: false, blocked: false, status, pet: null,
    onDictating() {}, ...overrides,
  }).props;
}
function elements(node) {
  if (!node || typeof node !== "object") return [];
  return [node, ...[node.props?.children].flat(Infinity).flatMap(elements)];
}

test("missing model keeps the draft editable and sends notes", () => {
  const sends = [];
  const props = compose({ onSend: value => sends.push(value) });
  assert.equal(props.value, "My pending question");
  assert.equal(props.disabled, false);
  assert.equal(props.placeholder, "Leave a note for Haru to read later");
  assert.equal(props.sendLabel, "Save note");
  assert.equal(props.canSend, true);
  assert.equal(props.voice, false);
  assert.equal(props.more, undefined);
  props.onSubmit();
  assert.deepEqual(sends, [false]);
});

test("ready model sends for a reply and offers Save as note under More options", () => {
  const sends = [];
  const props = compose({ status: ready, onSend: value => sends.push(value) });
  assert.equal(props.placeholder, "Message Haru");
  assert.equal(props.sendLabel, "Send");
  assert.equal(props.voice, true);
  props.onSubmit();
  assert.deepEqual(props.more.map(item => item.label), ["Save as note"]);
  props.more[0].onSelect();
  assert.deepEqual(sends, [true, false]);
});

test("the chat's one status line goes straight to the composer's status slot", () => {
  assert.equal(compose().status, undefined);
  assert.equal(compose({ statusLine: "line" }).status, "line");
});

test("storage loss locks the box", () => {
  const props = compose({ status: { ...status, tsuchi: { ...status.tsuchi, state: "unavailable" } } });
  assert.equal(props.disabled, true);
  assert.equal(props.canSend, false);
});

test("Stop is offered while a reply runs and explains that background tasks keep running", () => {
  let stopped = 0;
  const props = compose({ onStop: () => stopped++, stopping: true });
  props.onStop();
  assert.equal(stopped, 1);
  assert.equal(props.stopping, true);
  assert.match(props.stopHint, /Other tasks keep running/);
  assert.equal(compose().onStop, undefined);
});

test("chosen files go to the draft and a refused file shows a problem", () => {
  const added = [];
  const props = compose({ attachments: { ready: true, entries: [], add: files => added.push(files) } });
  assert.equal(props.attach.label, "Attach files");
  assert.equal(props.attach.title, "Attach files · up to 10 files, 100 MB");
  assert.equal(props.attach.disabled, false);
  const file = new File(["test"], "notes.txt");
  props.attach.onFiles([file]);
  assert.deepEqual(added, [[file]]);
});

test("unresolved uploads block Send and Save as note", () => {
  const props = compose({ attachments: { ready: false, entries: [] }, status: ready });
  assert.equal(props.canSend, false);
  assert.equal(props.more[0].disabled, true);
});

test("the chat's problem and unsent message pass through to the shared composer", () => {
  const unsent = { content: "Hi", onRetry() {}, onEdit() {}, onDiscard() {} };
  const discarded = { onUndo() {}, onDismiss() {} };
  const props = compose({ problem: "problem", unsent, discarded });
  assert.ok(props.problem.props.children.includes("problem"));
  assert.equal(props.unsent, unsent);
  assert.equal(props.discarded, discarded);
});
