import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const jsx = (type, props) => ({ type, props });
const ThisComputer = () => null;
const Troubleshooting = () => null;

const advancedSectionSource = ts.transpileModule(readFileSync(new URL("./AdvancedSection.tsx", import.meta.url), "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2022 },
}).outputText;

function load() {
  const source = advancedSectionSource;
  const modules = {
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "../../server/Activity": { default: "Activity" },
    "../../server/ConnectOtherApps": { default: "ConnectOtherApps" },
    "../../server/MemoryMeters": { default: "MemoryMeters" },
    "../../server/ThisComputer": { default: ThisComputer, Collapsible: "Collapsible", Troubleshooting },
  };
  const exports = {};
  runInNewContext(source, { exports, require: (name) => modules[name] ?? {} });
  return exports.default;
}

function nodes(node, out = []) {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { node.forEach((child) => nodes(child, out)); return out; }
  out.push(node);
  if (node.props && "children" in node.props) nodes(node.props.children, out);
  return out;
}
const expand = (node) => (typeof node?.type === "function" && node.type.name !== "ThisComputer" && node.type.name !== "Troubleshooting"
  ? node.type(node.props) : node);

test("Advanced in the Kadan app shows this computer with the shared troubleshooting", () => {
  const AdvancedSection = load();
  const open = () => {};
  const tree = AdvancedSection({ desktopMode: true, onOpenServerSettings: open });
  assert.equal(tree.type, ThisComputer);
  assert.equal(tree.props.onOpenServerSettings, open);
  const extras = nodes(expand(tree.props.troubleshooting)).map((node) => node.type);
  assert.ok(extras.includes("MemoryMeters"));
  assert.ok(extras.includes("Activity"));
  assert.ok(extras.includes("ConnectOtherApps"));
});

test("Advanced in a browser points to the Kadan app and keeps troubleshooting", () => {
  const AdvancedSection = load();
  const tree = AdvancedSection({ desktopMode: false });
  const all = nodes(tree);
  assert.ok(all.some((node) => node.type === "p" && /open the Kadan app/.test(node.props.children)));
  assert.ok(all.some((node) => node.type === Troubleshooting));
});
