import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import React from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

function plain(value) {
  return structuredClone(value);
}

const transpiledCache = new Map();

function loadTs(relativePath, modules = {}, globals = {}) {
  let source = transpiledCache.get(relativePath);
  if (source === undefined) {
    source = ts.transpileModule(
      readFileSync(new URL(relativePath, import.meta.url), "utf8"),
      {
        compilerOptions: {
          module: ts.ModuleKind.CommonJS,
          jsx: ts.JsxEmit.ReactJSX,
          target: ts.ScriptTarget.ES2022,
        },
      },
    ).outputText;
    transpiledCache.set(relativePath, source);
  }
  const exports = {};
  runInNewContext(source, {
    exports,
    require: (name) => modules[name] ?? {},
    ...globals,
  });
  return exports;
}

function makeStatus(overrides = {}) {
  return {
    can_manage: true,
    owner_password_configured: true,
    tailscale: {
      installed: true,
      platform: "linux",
      state: "connected",
      backend_state: "Running",
      online: true,
      dns_name: "home-pc.tail1234.ts.net",
      https_url: "https://home-pc.tail1234.ts.net",
      tailnet_name: "owner@example.com",
      account_name: "owner@example.com",
      auth_url: null,
      https_capable: true,
      funnel_capable: true,
      serve_enabled: false,
      funnel_enabled: false,
      sharing_mode: "off",
      target_port: 8000,
      conflict_target: null,
      activation_url: null,
      activation_kind: null,
      download_url: "https://tailscale.com/download/linux",
      permission_denied: false,
      message: "Tailscale is connected.",
      error_code: null,
      ...(overrides.tailscale || {}),
    },
    saved: {
      public_url: null,
      tailnet_url: null,
      provider: null,
      tailscale_serve_enabled: false,
      tailscale_funnel_enabled: false,
      updated_at: null,
      ...(overrides.saved || {}),
    },
    ...(overrides.root || {}),
  };
}

test("remoteAccess helpers call expected API endpoints", async () => {
  const calls = [];
  const mod = loadTs("./remoteAccess.ts", {
    "./api": {
      api: async (path, body, method) => {
        calls.push({ path, body, method });
        return { ok: true };
      },
    },
  });

  await mod.getRemoteAccessStatus();
  await mod.startTailscaleLogin();
  await mod.setTailscaleSharing("funnel");

  assert.deepEqual(plain(calls), [
    { path: "/remote-access/status", body: undefined, method: undefined },
    { path: "/remote-access/tailscale/login", body: {}, method: "POST" },
    { path: "/remote-access/tailscale/sharing", body: { mode: "funnel" }, method: "POST" },
  ]);
});

const iconStub = new Proxy({}, { get: () => () => null });

function loadUi() {
  return loadTs("./ui.tsx", {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "lucide-react": iconStub,
    "./confirmLabels": loadTs("./confirmLabels.ts"),
  });
}

function loadProblemMessage() {
  return loadTs("./ProblemMessage.tsx", {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "lucide-react": iconStub,
    "./problem": loadTs("./problem.ts"),
    "./ui": loadUi(),
  });
}

test("the guided setup shows only the first unfinished step and one badge", () => {
  const mod = loadTs("./remoteAccess.ts");
  const at = (passwordSet, overrides) => {
    const progress = mod.remoteAccessProgress(passwordSet, makeStatus(overrides));
    return [progress.current, progress.stage, plain(mod.remoteAccessBadge(progress))];
  };

  assert.deepEqual(at(false, { tailscale: { installed: false, state: "not_installed" } }), [
    "password", "off", { label: "Off", tone: "muted" },
  ]);
  assert.deepEqual(at(true, { tailscale: { installed: false, state: "not_installed" } }), [
    "install", "underway", { label: "Not finished", tone: "warn" },
  ]);
  assert.deepEqual(at(true, { tailscale: { state: "needs_login" } }), [
    "signin", "underway", { label: "Not finished", tone: "warn" },
  ]);
  assert.deepEqual(at(true, {}), ["sharing", "underway", { label: "Not finished", tone: "warn" }]);
  assert.deepEqual(at(true, { tailscale: { serve_enabled: true, sharing_mode: "tailnet" } }), [
    null, "on", { label: "On", tone: "ok" },
  ]);
  // Sharing left on after the password was removed: setup goes back to the password.
  assert.deepEqual(at(false, { tailscale: { serve_enabled: true, funnel_enabled: true, sharing_mode: "funnel" } }), [
    "password", "underway", { label: "Not finished", tone: "warn" },
  ]);
  // Without the Tailscale status, the Tailscale steps count as not done.
  assert.equal(mod.remoteAccessProgress(true, null).current, "install");
});

test("setup steps, sharing choices and the finished line use the agreed words", () => {
  const mod = loadTs("./remoteAccess.ts");
  assert.deepEqual([...mod.SETUP_STEPS], ["password", "install", "signin", "sharing"]);
  assert.deepEqual(plain(mod.SETUP_STEP_TITLES.password), {
    todo: "Create a Kadan password",
    done: "Kadan password created",
  });
  assert.deepEqual(plain(mod.SHARING_CHOICES).map((c) => [c.value, c.label]), [
    ["tailnet", "My devices only"],
    ["funnel", "My devices and apps I connect"],
  ]);
  const words = [
    ...Object.values(mod.SETUP_STEP_TITLES).flatMap((t) => [t.todo, t.done]),
    ...mod.SHARING_CHOICES.flatMap((c) => [c.label, c.hint]),
  ].join(" ");
  assert.doesNotMatch(words, /tailnet|HTTPS|router|owner/i);
  assert.equal(mod.sharingStatusLine("tailnet"), "Your devices can reach Kadan.");
  assert.equal(mod.sharingStatusLine("funnel"), "Your devices can reach Kadan. Apps you connect can use Group Chat.");

  const on = makeStatus({ tailscale: { serve_enabled: true, sharing_mode: "tailnet" } });
  assert.equal(mod.activeRemoteAddress(on), "https://home-pc.tail1234.ts.net");
  assert.equal(mod.activeRemoteAddress(makeStatus()), null);
});

test("the sign-in step has one plain hint and one action for each Tailscale state", () => {
  const mod = loadTs("./remoteAccess.ts");
  const view = (state, extra = {}, waiting = false) =>
    plain(mod.signinStepView(makeStatus({ tailscale: { state, ...extra } }).tailscale, waiting));

  assert.deepEqual(view("needs_login"), {
    hint: "Use the same Tailscale account on all your devices.",
    action: "signin",
  });
  assert.equal(view("needs_login", {}, true).hint, "Finish signing in to Tailscale in your browser.");
  assert.deepEqual(view("service_stopped"), { hint: "Open the Tailscale app on this computer.", action: "none" });
  assert.equal(view("needs_approval").action, "none");
  assert.equal(view("needs_approval", { activation_url: "https://login.tailscale.com/admin" }).action, "approve");
  assert.deepEqual(view("stopped"), { hint: "Tailscale is paused on this computer.", action: "resume" });
  assert.equal(view("starting").action, "none");
  assert.deepEqual(view("error", { message: "tailscaled: backend error 0x2" }), {
    hint: "Can't check Tailscale.",
    action: "signin",
    detail: "tailscaled: backend error 0x2",
  });
});

function renderStep(props) {
  const remoteAccessMod = loadTs("./remoteAccess.ts");
  const { default: TailscaleSetupSection } = loadTs("./TailscaleSetupSection.tsx", {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "lucide-react": iconStub,
    "./remoteAccess": remoteAccessMod,
    "./ProblemMessage": loadProblemMessage(),
    "./ui": loadUi(),
  });
  const noop = () => {};
  return renderToStaticMarkup(
    React.createElement(TailscaleSetupSection, {
      status: makeStatus(),
      busy: null,
      checking: false,
      waitingForSignIn: false,
      authUrl: null,
      activation: null,
      sharingChoice: "tailnet",
      onSharingChoice: noop,
      onSignIn: noop,
      onTurnOn: noop,
      onCheckNow: noop,
      ...props,
    }),
  );
}

test("each Tailscale step shows one main action and at most one Check now", () => {
  const install = renderStep({
    step: "install",
    status: makeStatus({ tailscale: { installed: false, state: "not_installed" } }),
  });
  assert.match(install, /Download Tailscale/);
  assert.match(install, /href="https:\/\/tailscale.com\/download\/linux"/);
  assert.equal(install.match(/Check now/g).length, 1);
  assert.equal(install.match(/class="button primary"/g).length, 1);

  const signin = renderStep({ step: "signin", status: makeStatus({ tailscale: { state: "needs_login" } }) });
  assert.match(signin, /Sign in to Tailscale/);
  assert.equal(signin.match(/Check now/g).length, 1);

  const waiting = renderStep({
    step: "signin",
    status: makeStatus({ tailscale: { state: "needs_login" } }),
    waitingForSignIn: true,
    authUrl: "https://login.tailscale.com/a/abc",
  });
  assert.match(waiting, /Finish signing in to Tailscale in your browser\./);
  assert.match(waiting, /Open sign-in page/);
  assert.match(waiting, /Get a new sign-in link/);
  assert.equal(waiting.match(/class="button primary"/g).length, 1);

  const sharing = renderStep({ step: "sharing" });
  assert.match(sharing, /My devices only/);
  assert.match(sharing, /My devices and apps I connect/);
  assert.match(sharing, />Turn on</);
  assert.doesNotMatch(sharing, /Check now|HTTPS|router|tailnet</i);

  const busy = renderStep({ step: "sharing", busy: "tailnet" });
  assert.match(busy, /Turning on…/);

  const activation = renderStep({
    step: "sharing",
    activation: { url: "https://login.tailscale.com/f/funnel", kind: "funnel", retryMode: "funnel", message: "Funnel not enabled" },
  });
  assert.match(activation, /Follow the instructions in your Tailscale settings, then select Try again\./);
  assert.match(activation, /Open Tailscale settings/);
  assert.match(activation, /Try again/);
  assert.doesNotMatch(activation, /My devices only/);
});

function loadSettings(overrides = {}) {
  return loadTs("./RemoteAccessSettings.tsx", {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "lucide-react": iconStub,
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./ProblemMessage": loadProblemMessage(),
    "./problem": loadTs("./problem.ts"),
    "./ui": loadUi(),
    "./TailscaleSetupSection": { default: "TailscaleSetupSection" },
    "./remoteAccess": loadTs("./remoteAccess.ts"),
    "./auth": loadTs("./auth.ts"),
    ...overrides,
  });
}

test("the section opens with one sentence and Back to Group Chat when linked from there", () => {
  const { default: RemoteAccessSettings } = loadSettings();
  const html = renderToStaticMarkup(
    React.createElement(RemoteAccessSettings, { onBackToGroupChat: () => {} }),
  );
  assert.match(html, /Use Kadan from your phone or another computer\./);
  assert.match(html, /Back to Group Chat/);
  assert.match(html, /Loading…/);
  assert.doesNotMatch(html, /owner|Remote access/i);
});

test("signed-in devices show the name and when they were last active, never an address", () => {
  const { DeviceList } = loadSettings();
  const sessions = [
    { id: "a", label: "Phone", client_ip: "100.64.0.7", created_at: "", last_used_at: "2026-11-30T10:00:00Z", expires_at: "", current: false },
    { id: "b", label: "Laptop", client_ip: "100.64.0.8", created_at: "", last_used_at: "2026-11-30T11:00:00Z", expires_at: "", current: true },
  ];
  const html = renderToStaticMarkup(
    React.createElement(DeviceList, { sessions, isLocal: true, busy: false, onSignOut() {}, onSignOutAll() {} }),
  );
  assert.match(html, /Phone/);
  assert.match(html, /This device/);
  assert.match(html, /Last active/);
  assert.match(html, /Sign out all devices/);
  assert.doesNotMatch(html, /100\.64/);

  const remote = renderToStaticMarkup(
    React.createElement(DeviceList, { sessions, isLocal: false, busy: false, onSignOut() {}, onSignOutAll() {} }),
  );
  assert.match(remote, /Sign out other devices/);

  const empty = renderToStaticMarkup(
    React.createElement(DeviceList, { sessions: [], isLocal: true, busy: false, onSignOut() {}, onSignOutAll() {} }),
  );
  assert.match(empty, /No devices are signed in\./);
});

test("the address card names the address and copies it", () => {
  const { AddressCard } = loadSettings();
  const html = renderToStaticMarkup(
    React.createElement(AddressCard, { address: "http://192.168.1.50:8000" }, "Paste it."),
  );
  assert.match(html, /Your Kadan address/);
  assert.match(html, /aria-label="Copy address"/);
  assert.match(html, /http:\/\/192\.168\.1\.50:8000/);
});
