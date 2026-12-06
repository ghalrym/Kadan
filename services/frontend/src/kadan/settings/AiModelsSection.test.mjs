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
  license: "apache-2.0", license_notice: null, license_url: "https://example.com/license",
  ...extra,
});
const rows = [
  { capability: { id: "inkling-2-mini", label: "Language" }, model: model("inkling-2-mini-iq4-nl", "complete") },
  { capability: { id: "flux.2-klein-4b", label: "Image" }, model: model("flux.2-klein-4b", "not_downloaded") },
];

function section(modelsState, serverConnection = { state: "connected", mode: null, retry() {}, openSignIn() {} }, settingsOverrides = {}) {
  const runtime = hooks();
  const module = load("./AiModelsSection.tsx", {
    react: runtime.react,
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "../../hikari/api/settings": { ...settings, ...settingsOverrides },
    "../../server/abilities": abilities,
    "../../server/api": { formatBytes: (bytes) => `${bytes} B` },
    "../../server/useModels": { useModels: () => modelsState },
    "../ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "../NetworkAgentSwitcher": { default: "NetworkAgentSwitcher" },
    "../networkAgents": {
      listNetworkAgents: async () => [],
      hikariBaseForMachine: () => "/hikari",
    },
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
  const all = (tree) => nodes(tree).flatMap((node) => (typeof node.type === "function"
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

test("clicking Download or Download everything starts downloading directly with no license popup", async () => {
  const downloaded = [];
  const { render, all } = section(
    models({
      run: async (fn) => {
        await fn(new AbortController().signal);
        return true;
      },
    }),
    undefined,
    {
      downloadModels: async (pending, _signal, baseUrl) => {
        downloaded.push({ ids: Array.from(pending, (row) => row.model.id), baseUrl });
        return pending;
      },
    },
  );
  const view = all(render());
  assert.equal(view.some((node) => node.type === "dialog"), false);
  assert.equal(text(view).includes("license"), false);

  view.find((node) => node.type === "button" && text(node) === "Download").props.onClick();
  view.find((node) => node.type === "button" && text(node) === "Download everything").props.onClick();
  await Promise.resolve();

  assert.deepEqual(downloaded, [
    { ids: ["flux.2-klein-4b"], baseUrl: "/hikari" },
    { ids: ["flux.2-klein-4b"], baseUrl: "/hikari" },
  ]);
  assert.equal(all(render()).some((node) => node.type === "dialog"), false);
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

test("Qwen 4 35B controls use plain language, map all 6 variants, hide Inkling-only options, and explain shared downloads", () => {
  const qwenRows = [
    {
      capability: { id: "inkling-2-mini", label: "Language" },
      model: model("qwen4-35b-q4-engram-q8", "not_downloaded", {
        display_name: "Qwen 4 35B (UD-Q4_K_XL, Engram Q8_0)",
        total_bytes: 25_000_000_000,
        estimated_bytes: 25_000_000_000,
        remaining_download_bytes: 4_800_000_000,
      }),
    },
    rows[1],
  ];
  const ran = [];
  const { render, all } = section(models({
    rows: qwenRows,
    run: async (fn) => {
      ran.push(fn);
      return true;
    },
  }));
  const view = all(render());
  const fullText = text(view);

  // Plain-language Qwen 4 name & shared download note, with zero technical jargon.
  // The plain model name sits on the size line for pointing at, not in the row text.
  const sizeLines = view.filter((node) => node.props?.className === "models-name").map((node) => node.props.title);
  assert.ok(sizeLines.some((title) => /Qwen 4 35B \(Standard, Higher accuracy memory\)/.test(title ?? "")));
  assert.match(fullText, /4800000000 B to download \(shared files reused\)/);
  for (const jargon of ["UD-IQ2_S", "UD-Q4_K_XL", "UD-Q8_K_XL", "IQ4_NL", "Q8_0", "GGUF", "Engram", "Docker"]) {
    assert.equal(fullText.includes(jargon), false, `Visible text must not include ${jargon}`);
  }

  // Inkling-only controls (Content filter / Unfiltered / Chat AI model size) are hidden while Qwen 4 is active.
  const choices = view.filter((node) => node.type === "Choice");
  const choiceLabels = choices.map((choice) => choice.props.label);
  assert.deepEqual(choiceLabels, ["Chat AI model", "Size & quality", "Built-in knowledge"]);
  assert.equal(fullText.includes("Content filter"), false);
  assert.equal(fullText.includes("Unfiltered"), false);

  const sizeChoice = choices.find((c) => c.props.label === "Size & quality");
  assert.equal(sizeChoice.props.value, "q4");
  assert.deepEqual(Array.from(sizeChoice.props.options, (o) => o.label), ["Compact", "Standard", "Higher quality"]);

  const memoryChoice = choices.find((c) => c.props.label === "Built-in knowledge");
  assert.equal(memoryChoice.props.value, "q8");
  assert.deepEqual(Array.from(memoryChoice.props.options, (o) => o.label), ["Balanced", "Higher accuracy"]);

  // Changing size or built-in knowledge triggers a settings update.
  sizeChoice.props.onChange("q2");
  memoryChoice.props.onChange("q4");
  assert.equal(ran.length, 2);
});
