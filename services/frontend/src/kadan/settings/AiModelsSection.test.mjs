import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

function load(path, modules = {}) {
  const source = ts.transpileModule(readFileSync(new URL(path, import.meta.url), "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const exports = {};
  runInNewContext(source, { exports, require: (name) => modules[name] ?? {} });
  return exports;
}

const settings = load("../../hikari/api/settings.ts", { "../data/models": load("../../hikari/data/models.ts") });
const abilities = load("../../server/abilities.ts", { "../hikari/api/settings": settings });
const jsx = (type, props) => ({ type, props });

/** A tiny hook runtime: state lives by call order, effects are skipped. */
function hooks() {
  const states = [];
  let index = 0;
  return {
    states,
    reset: () => { index = 0; },
    react: {
      useState: (initial) => {
        const slot = index++;
        if (!(slot in states)) states[slot] = initial;
        return [states[slot], (value) => { states[slot] = typeof value === "function" ? value(states[slot]) : value; }];
      },
      useEffect: () => {},
      useRef: (value) => ({ current: value }),
      useId: () => "id",
    },
  };
}

function nodes(node, out = []) {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { node.forEach((child) => nodes(child, out)); return out; }
  out.push(node);
  if (node.props && "children" in node.props) nodes(node.props.children, out);
  return out;
}
const text = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node !== "object") return String(node);
  if (Array.isArray(node)) return node.map(text).join("");
  return node.props && "children" in node.props ? text(node.props.children) : "";
};

const model = (id, status, extra = {}) => ({
  id, display_name: id, status, total_bytes: 0, estimated_bytes: 2 ** 30, downloaded_bytes: 0, error: null,
  license: "Apache-2.0", license_notice: "Apache 2.0.", license_url: "https://example.com/license", license_acknowledgement_required: true,
  ...extra,
});
const rows = [
  { capability: { id: "inkling-2-mini", label: "Language" }, model: model("inkling-2-mini-iq4-nl", "complete") },
  { capability: { id: "flux.2-klein-4b", label: "Image" }, model: model("flux.2-klein-4b", "not_downloaded") },
];

function section(modelsState, serverConnection = { state: "connected", mode: null, retry() {}, openSignIn() {} }) {
  const runtime = hooks();
  const module = load("./AiModelsSection.tsx", {
    react: runtime.react,
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "../../hikari/api/settings": settings,
    "../../server/abilities": abilities,
    "../../server/api": { formatBytes: (bytes) => `${bytes} B` },
    "../../server/useModels": { useModels: () => modelsState },
    "../ProblemMessage": { default: "ProblemMessage" },
    "../serverConnection": { useServerConnection: () => serverConnection },
    "../ui": {
      Button: (props) => ({ type: "button", props: { ...props, disabled: props.disabled || props.busy } }),
      Choice: "Choice",
      Loading: "Loading",
      Notice: "Notice",
      StatusPill: "StatusPill",
    },
  });
  const render = (props = {}) => {
    runtime.reset();
    return module.default({ onOpenSection: () => {}, ...props });
  };
  const all = (tree) => nodes(tree).flatMap((node) => (typeof node.type === "function" && node.type.name !== "DownloadDialog"
    ? nodes(node.type(node.props)) : [node]));
  return { render, runtime, all, module };
}

const models = (extra = {}) => ({
  rows, error: "", actionError: "", needsRefresh: false, submitting: false, run: async () => true, reload: () => {}, ...extra,
});

test("AI models shows each ability and offers the download for missing ones", () => {
  const { render, all } = section(models());
  const view = all(render());
  const content = text(view.filter((node) => node.type === "strong"));
  assert.match(content, /Chat & thinking/);
  assert.match(content, /Images/);
  const buttons = view.filter((node) => node.type === "button").map(text);
  assert.ok(buttons.includes("Download everything"));
  assert.ok(buttons.includes("Download"));
  assert.ok(view.some((node) => node.type === "StatusPill" && text(node) === "More downloads needed"));
});

test("downloads need the license accepted first", () => {
  const { render, all } = section(models());
  all(render()).find((node) => node.type === "button" && text(node) === "Download").props.onClick();
  const dialog = nodes(render()).find((node) => node.type?.name === "DownloadDialog");
  assert.ok(dialog, "the download dialog opens");
  assert.equal(dialog.props.pending.length, 1);

  const own = section(models());
  const show = () => { own.runtime.reset(); return all(own.module.DownloadDialog(dialog.props)); };
  let view = show();
  assert.match(text(view.find((node) => node.type === "h2")), /Download Images\?/);
  assert.ok(view.some((node) => node.type === "a" && node.props.href === "https://example.com/license"));
  const accept = () => view.find((node) => node.type === "button" && text(node) === "Accept and download");
  assert.equal(accept().props.disabled, true);

  view.find((node) => node.type === "input" && node.props.type === "checkbox").props.onChange({ target: { checked: true } });
  view = show();
  assert.equal(accept().props.disabled, false);
});

test("a part of Kadan that isn't running points to Advanced", () => {
  const opened = [];
  const stopped = [rows[0], { capability: { id: "flux.2-klein-4b", label: "Image" }, model: null }];
  const { render, all } = section(models({ rows: stopped }));
  all(render({ onOpenSection: (id) => opened.push(id) }))
    .find((node) => node.type === "button" && text(node) === "Open Advanced").props.onClick();
  assert.deepEqual(opened, ["advanced"]);
});

test("AI models shows a calm notice when Kadan isn't connected", () => {
  const { render, all } = section(
    models({ rows: null }),
    { state: "disconnected", mode: "host", retry() {}, openSignIn() {} },
  );
  const view = all(render({ desktopMode: true }));
  const notice = view.find((node) => node.type === "Notice");
  assert.ok(notice);
  assert.match(text(notice), /AI models aren't connected/);
});
