import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const transpiledCache = new Map();

function loadTs(url, mocks = {}) {
  const key = url.href;
  let source = transpiledCache.get(key);
  if (source === undefined) {
    source = ts.transpileModule(readFileSync(url, "utf8"), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
    }).outputText;
    transpiledCache.set(key, source);
  }
  const exports = {};
  runInNewContext(source, {
    exports,
    require: name => {
      assert.ok(name in mocks, `Unexpected require(${name})`);
      return mocks[name];
    },
  });
  return exports;
}

const sections = loadTs(new URL("./sections.ts", import.meta.url));

function elements(node) {
  if (!node || typeof node !== "object") return [];
  return [node, ...[node.props?.children].flat(Infinity).flatMap(child => elements(child ?? null))];
}

function textOf(node) {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  return [node.props?.children].flat(Infinity).map(textOf).join("");
}

const ready = { tsuchi: { state: "ready", message: "" }, hikari: { state: "ready", message: "", model_id: "m" } };

test("Settings has seven sections in the agreed order and groups with stable ids", () => {
  assert.deepEqual(
    [...sections.SETTINGS_SECTIONS].map(section => [section.id, section.title, section.group]),
    [
      ["your-agent", "Your agent", "personal"],
      ["appearance", "Appearance", "personal"],
      ["ai-models", "AI models", "personal"],
      ["coding-tools", "Coding tools", "work"],
      ["computers", "Computers & folders", "work"],
      ["remote-access", "Access from other devices", "system"],
      ["advanced", "Advanced", "system"],
    ],
  );
  assert.deepEqual([...sections.SETTINGS_GROUPS].map(group => [group.id, group.title]), [
    ["personal", "General"],
    ["work", "Tasks"],
    ["system", "Connections & app"],
  ]);
  for (const section of sections.SETTINGS_SECTIONS) {
    assert.ok(sections.settingsSectionDescription(section.id).length > 0, section.id);
  }
  assert.equal(sections.DEFAULT_SETTINGS_SECTION, "your-agent");
  assert.equal(sections.isSettingsSectionId("remote-access"), true);
  assert.equal(sections.isSettingsSectionId("kadan-server"), false);
  assert.equal(sections.settingsSectionTitle("computers"), "Computers & folders");
});

test("Settings links round-trip through the address", () => {
  assert.equal(sections.settingsHash(), "#settings");
  assert.equal(sections.settingsHash("ai-models"), "#settings/ai-models");
  for (const section of sections.SETTINGS_SECTIONS) {
    assert.deepEqual({ ...sections.parseSettingsHash(sections.settingsHash(section.id)) }, { section: section.id });
  }
  assert.deepEqual({ ...sections.parseSettingsHash("#settings") }, { section: "your-agent" });
  assert.deepEqual({ ...sections.parseSettingsHash("#settings/unknown") }, { section: "your-agent" });
  assert.equal(sections.parseSettingsHash(""), null);
  assert.equal(sections.parseSettingsHash("#work/thr-1"), null);
  assert.equal(sections.parseSettingsHash("#settingsx"), null);
});

test("settingsAttention speaks only when something needs fixing", () => {
  assert.equal(sections.settingsAttention(null), null);
  assert.equal(sections.settingsAttention(ready), null);
  assert.deepEqual(
    { ...sections.settingsAttention({ ...ready, tsuchi: { state: "unavailable", message: "refused" } }) },
    { message: "Can't connect to Kadan.", retry: true },
  );
  const notReady = sections.settingsAttention({
    ...ready,
    hikari: { state: "model_required", message: "", model_id: null, download_state: "not_downloaded" },
  });
  assert.equal(notReady.message, "Chat isn't ready yet.");
  assert.deepEqual({ ...notReady.action }, { label: "Set up chat", section: "ai-models" });
  assert.equal(
    sections.settingsAttention({ ...ready, hikari: { state: "unavailable", message: "", model_id: null } }).message,
    "Chat isn't ready yet.",
  );
  assert.equal(
    sections.settingsAttention({
      ...ready,
      hikari: { state: "model_required", message: "", model_id: null, download_state: "downloading" },
    }),
    null,
  );
});

function renderSettings(props) {
  const jsx = (type, p) => ({ type, props: p });
  const components = Object.fromEntries(sections.SETTINGS_SECTIONS.map(section => [section.id, `Section:${section.id}`]));
  const SettingsPage = loadTs(new URL("../SettingsPage.tsx", import.meta.url), {
    react: { useState: initial => [initial, () => {}] },
    "./ui": { ScreenHeader: "ScreenHeader" },
    "./PetAvatar": { UserAvatar: "UserAvatar" },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./settings/registry": { SECTION_COMPONENTS: components },
    "./settings/sections": sections,
  }).default;
  return SettingsPage({ desktopMode: false, status: null, onSection() {}, onChanged() {}, ...props });
}

test("the Settings page lists every section and shows only the chosen one", () => {
  const opened = [];
  const tree = renderSettings({ section: "coding-tools", onSection: id => opened.push(id) });
  const nodes = elements(tree);
  const nav = nodes.find(node => node.type === "nav");
  const buttons = elements(nav).filter(node => node.type === "button");
  assert.deepEqual(buttons.map(textOf), [...sections.SETTINGS_SECTIONS].map(section => section.title));
  const current = buttons.filter(button => button.props["aria-current"] === "page");
  assert.deepEqual(current.map(textOf), ["Coding tools"]);
  const shown = nodes.filter(node => typeof node.type === "string" && node.type.startsWith("Section:"));
  assert.deepEqual(shown.map(node => node.type), ["Section:coding-tools"]);
  assert.equal(nodes.find(node => node.props?.id === "settings-section-title").props.children, "Coding tools");
  assert.equal(
    nodes.find(node => node.props?.className === "settings-section-description").props.children,
    sections.settingsSectionDescription("coding-tools"),
  );
  assert.deepEqual(
    nodes.filter(node => node.props?.className === "settings-nav-heading").map(textOf),
    ["General", "Tasks", "Connections & app"],
  );
  assert.equal(nodes.some(node => node.props?.["aria-label"] === "Refresh settings"), false);
  buttons[5].props.onClick();
  assert.deepEqual(opened, ["remote-access"]);
});

test("the Settings page opens at Your agent and passes direct links, destination handoffs, and Group Chat return to the section", () => {
  const back = () => {};
  const openChats = () => {};
  const openSpace = () => {};
  const openSites = () => {};
  const first = elements(renderSettings({ onOpenChats: openChats, onOpenSpace: openSpace, onOpenSites: openSites }))
    .find(node => node.type === "Section:your-agent");
  assert.equal(first.props.linked, false);
  assert.equal(first.props.onOpenChats, openChats);
  assert.equal(first.props.onOpenSpace, openSpace);
  assert.equal(first.props.onOpenSites, openSites);
  const linked = elements(renderSettings({ section: "remote-access", linked: true, onBackToGroupChat: back }))
    .find(node => node.type === "Section:remote-access");
  assert.equal(linked.props.linked, true);
  assert.equal(linked.props.onBackToGroupChat, back);
});

test("on a phone, Settings opens at the list of sections and a picked section opens on its own page", () => {
  const list = renderSettings({});
  assert.ok(list.props.className.includes("is-phone-list"));
  const linked = renderSettings({ section: "appearance" });
  assert.ok(linked.props.className.includes("is-phone-section"));
  const head = elements(linked).find(node => node.type === "ScreenHeader");
  assert.equal(head.props.leading.props["aria-label"], "All settings");
  assert.ok(textOf(head).includes("Appearance"));
});

test("when multiple agents exist, Settings lists one General tab per agent", () => {
  const pickedMachines = [];
  const pickedSections = [];
  const agents = [
    { machine_id: "m-mi", effective_display_name: "Mi", online: true },
    { machine_id: "m-yu", effective_display_name: "Yu", online: true },
  ];
  const tree = renderSettings({
    section: "your-agent",
    networkAgents: agents,
    selectedMachineId: "m-yu",
    onSelectMachine: id => pickedMachines.push(id),
    onSection: id => pickedSections.push(id),
  });
  const nodes = elements(tree);
  const nav = nodes.find(node => node.type === "nav");
  const buttons = elements(nav).filter(node => node.type === "button");
  assert.deepEqual(buttons.slice(0, 2).map(textOf), ["Your agent: Mi", "Your agent: Yu"]);
  const current = buttons.filter(button => button.props["aria-current"] === "page");
  assert.deepEqual(current.map(textOf), ["Your agent: Yu"]);
  assert.equal(nodes.find(node => node.props?.id === "settings-section-title").props.children, "Your agent: Yu");
  buttons[0].props.onClick();
  assert.deepEqual(pickedMachines, ["m-mi"]);
  assert.deepEqual(pickedSections, ["your-agent"]);
});
