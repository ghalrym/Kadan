import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { afterEach, beforeEach, test } from "node:test";
import ts from "typescript";

const moduleUrl = (source) => `data:text/javascript,${encodeURIComponent(source)}`;

let lastRollbackCall = null;
let lastDeleteCall = null;
let lastSessionCalls = [];
let bridgeConfigs = [];

const reactUrl = moduleUrl(`
  export const state = [];
  let cursor = 0;
  export const begin = () => { cursor = 0; };
  export const useEffect = () => {};
  export const useCallback = fn => fn;
  export const useRef = current => ({ current });
  export function useState(initial) {
    const index = cursor++;
    if (!(index in state)) state[index] = typeof initial === 'function' ? initial() : initial;
    return [state[index], next => {
      state[index] = typeof next === 'function' ? next(state[index]) : next;
    }];
  }
`);
const jsxUrl = moduleUrl(`
  export const elements = [];
  export const jsx = (type, props, key) => {
    const element = { type, props, key };
    elements.push(element);
    return element;
  };
  export const jsxs = jsx;
  export const Fragment = 'Fragment';
`);

const icons = [
  "ArrowLeft",
  "Check",
  "Copy",
  "ExternalLink",
  "History",
  "MessageSquare",
  "RotateCcw",
  "Trash2",
  "X",
];

const viewerUrl = new URL("./SiteViewer.tsx", import.meta.url).href;
const sitesShimUrl = moduleUrl(`
  export * from ${JSON.stringify(new URL("./sites.ts", import.meta.url).href)};
  export async function rollbackSite(agentKey, siteId, target) {
    return globalThis.__siteViewerHooks.rollbackSite(agentKey, siteId, target);
  }
  export async function deleteAgentSite(agentKey, siteId) {
    return globalThis.__siteViewerHooks.deleteAgentSite(agentKey, siteId);
  }
  export async function createSiteSession(siteId, opts, agentKey) {
    return globalThis.__siteViewerHooks.createSiteSession(siteId, opts, agentKey);
  }
`);
const mocks = {
  react: reactUrl,
  "react/jsx-runtime": jsxUrl,
  "lucide-react": moduleUrl(icons.map((name) => `export const ${name} = '${name}';`).join("\n")),
  "./ConfirmDialog": moduleUrl("export default 'ConfirmDialog';"),
  "./ProblemMessage": moduleUrl("export default 'ProblemMessage';"),
  "./siteBridge": moduleUrl("export const createSiteBridge = (cfg) => { globalThis.__siteViewerHooks.bridgeConfigs.push(cfg); return { destroy() {} }; };"),
  "./sites": sitesShimUrl,
  "./ui": moduleUrl("export const Button = 'Button'; export const EmptyState = 'EmptyState'; export const Loading = 'Loading'; export const Notice = 'Notice'; export const StatusPill = 'StatusPill';"),
};

const loader = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL === viewerUrl) {
      const url =
        mocks[specifier] ??
        (["./problem", "./spaceItems"].includes(specifier)
          ? new URL(`${specifier}.ts`, import.meta.url).href
          : null);
      if (url) return { url, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url !== viewerUrl) return nextLoad(url, context);
    const { outputText } = ts.transpileModule(readFileSync(new URL(url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
    });
    return { format: "module", source: outputText, shortCircuit: true };
  },
});

const { state, begin } = await import(reactUrl);
const { elements } = await import(jsxUrl);
const { default: SiteViewer } = await import(viewerUrl);
loader.deregister();

// Slots follow SiteViewer's useState calls.
const SESSION = 0,
  IFRAME_SRC = 1,
  SESSION_LOADING = 2,
  VERSIONS = 5,
  HISTORY_OPEN = 9,
  PREVIEW_VERSION_ID = 10,
  SHARE_NUDGE_OPEN = 14,
  CONFIRM_DELETE = 17;

const site = {
  id: "site-1",
  agent_key: "kadan",
  slug: "habit-tracker",
  title: "Habit Tracker",
  description: "Daily check-ins",
  current_version_id: "ver-2",
  current_version: {
    id: "ver-2",
    site_id: "site-1",
    version_number: 2,
    summary: "Added weekly chart",
    entry_file: "index.html",
    file_count: 3,
    total_bytes: 4096,
    source: "agent",
    created_at: "2026-12-07T15:00:00Z",
  },
  state_revision: 2,
  created_at: "2026-12-01T10:00:00Z",
  updated_at: "2026-12-07T15:00:00Z",
};

const versions = [
  {
    id: "ver-2",
    site_id: "site-1",
    version_number: 2,
    summary: "Added weekly chart",
    entry_file: "index.html",
    file_count: 3,
    total_bytes: 4096,
    source: "agent",
    created_at: "2026-12-07T15:00:00Z",
  },
  {
    id: "ver-1",
    site_id: "site-1",
    version_number: 1,
    summary: "Initial version",
    entry_file: "index.html",
    file_count: 2,
    total_bytes: 2048,
    source: "agent",
    created_at: "2026-12-06T12:00:00Z",
  },
];

const tailscaleOn = {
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
    tailnet_name: "example.ts.net",
    account_name: "andrew",
    auth_url: null,
    https_capable: true,
    funnel_capable: false,
    serve_enabled: true,
    funnel_enabled: false,
    sharing_mode: "tailnet",
    target_port: 8000,
    conflict_target: null,
    activation_url: null,
    activation_kind: null,
    download_url: "https://tailscale.com/download",
    permission_denied: false,
    message: "",
    error_code: null,
  },
  saved: {
    public_url: null,
    tailnet_url: "https://home-pc.tail1234.ts.net",
    provider: "tailscale",
    tailscale_serve_enabled: true,
    tailscale_funnel_enabled: false,
    updated_at: "2026-12-07T00:00:00Z",
  },
};

const origNavigatorDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");

beforeEach(() => {
  state.length = 0;
  lastRollbackCall = null;
  lastDeleteCall = null;
  lastSessionCalls = [];
  bridgeConfigs = [];
  globalThis.__siteViewerHooks = {
    bridgeConfigs,
    rollbackSite: async (agentKey, siteId, target) => {
      lastRollbackCall = { agentKey, siteId, target };
      return { ...site, current_version_id: target.version_id, current_version: versions[1] };
    },
    deleteAgentSite: async (agentKey, siteId) => {
      lastDeleteCall = { agentKey, siteId };
    },
    createSiteSession: async (siteId, opts, agentKey) => {
      lastSessionCalls.push({ siteId, opts, agentKey });
      return {
        token: "kdn_site_tok",
        site_id: siteId,
        slug: "habit-tracker",
        version_id: opts?.version_id ?? null,
        expires_at: "2026-12-07T20:00:00Z",
        expires_in: 900,
        content_url: "/kadan/api/sites/content/kdn_site_tok/habit-tracker/",
        shell_url: "/sites/habit-tracker/",
      };
    },
  };
});

afterEach(() => {
  delete globalThis.__siteViewerHooks;
  if (origNavigatorDesc) Object.defineProperty(globalThis, "navigator", origNavigatorDesc);
  else delete globalThis.navigator;
});

function render(overrides = {}) {
  begin();
  elements.length = 0;
  return SiteViewer({
    agentKey: "kadan",
    agentName: "Mi",
    site,
    remoteAccess: null,
    onBack() {},
    onSiteUpdated() {},
    onSiteDeleted() {},
    onAskAgentToEdit() {},
    onOpenSettings() {},
    ...overrides,
  });
}

const find = (type) => elements.filter((el) => el.type === type);
const textOf = (node) => {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  return [node.props?.children, node.props?.actions, node.props?.action].flat(Infinity).map(textOf).join("");
};

test("renders sandboxed iframe with exact sandbox flags, no-referrer policy, and open-in-new-tab shell link", () => {
  render();
  state[SESSION] = {
    token: "kdn_site_tok",
    site_id: "site-1",
    slug: "habit-tracker",
    version_id: null,
    expires_at: "2026-12-07T20:00:00Z",
    expires_in: 900,
    content_url: "/kadan/api/sites/content/kdn_site_tok/habit-tracker/",
    shell_url: "/sites/habit-tracker/",
  };
  state[IFRAME_SRC] = "/kadan/api/sites/content/kdn_site_tok/habit-tracker/";
  state[SESSION_LOADING] = false;
  render();

  const [iframe] = find("iframe");
  assert.ok(iframe);
  assert.equal(iframe.props.sandbox, "allow-scripts allow-forms allow-downloads allow-popups allow-modals");
  assert.equal(iframe.props.referrerPolicy, "no-referrer");
  assert.equal(iframe.props.src, "/kadan/api/sites/content/kdn_site_tok/habit-tracker/");

  const openLink = find("a").find((el) => textOf(el).includes("Open in new tab"));
  assert.ok(openLink);
  assert.equal(openLink.props.href, "/sites/habit-tracker/");
  assert.equal(openLink.props.target, "_blank");
});

test("Copy link copies the Tailscale URL when enabled, or opens the friendly Access settings nudge when disabled", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const copied = [];
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      clipboard: {
        writeText: async (text) => {
          copied.push(text);
        },
      },
    },
  });

  // Tailscale enabled -> copies private https://<machine>.ts.net/sites/<slug>/ URL
  render({ remoteAccess: tailscaleOn });
  const copyBtnOn = find("Button").find((b) => textOf(b).includes("Copy link"));
  copyBtnOn.props.onClick();
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(copied, ["https://home-pc.tail1234.ts.net/sites/habit-tracker/"]);

  // Tailscale disabled -> opens friendly nudge to Settings > Access from other devices
  state.length = 0;
  const settingsOpened = [];
  render({ remoteAccess: null, onOpenSettings: (section) => settingsOpened.push(section) });
  const copyBtnOff = find("Button").find((b) => textOf(b).includes("Copy link"));
  copyBtnOff.props.onClick();
  assert.equal(state[SHARE_NUDGE_OPEN], true);
  render({ remoteAccess: null, onOpenSettings: (section) => settingsOpened.push(section) });

  const nudge = find("Notice").find((n) => textOf(n).includes("Settings › Access from other devices"));
  assert.ok(nudge);
  const openAccessBtn = find("Button").find((b) => textOf(b).includes("Open Access settings"));
  assert.ok(openAccessBtn);
  openAccessBtn.props.onClick();
  assert.deepEqual(settingsOpened, ["remote-access"]);
});

test("version history previews an earlier version and restores it with one click", async () => {
  const updatedSites = [];
  render({ onSiteUpdated: (next) => updatedSites.push(next) });
  state[VERSIONS] = versions;
  state[HISTORY_OPEN] = true;
  render({ onSiteUpdated: (next) => updatedSites.push(next) });

  const history = elements.find((el) => el.props?.className === "site-history-panel");
  assert.ok(history);
  const historyText = textOf(history);
  assert.ok(historyText.includes("Version 2"));
  assert.ok(historyText.includes("Added weekly chart"));
  assert.ok(historyText.includes("Version 1"));
  assert.ok(historyText.includes("Initial version"));

  const previewBtn = find("Button").find((b) => textOf(b) === "Preview");
  assert.ok(previewBtn);
  previewBtn.props.onClick();
  assert.equal(state[PREVIEW_VERSION_ID], "ver-1");

  render({ onSiteUpdated: (next) => updatedSites.push(next) });
  const previewBanner = find("Notice").find((n) => textOf(n).includes("Previewing version 1"));
  assert.ok(previewBanner);

  const restoreBtn = find("Button").find((b) => textOf(b).includes("Restore version 1"));
  assert.ok(restoreBtn);
  restoreBtn.props.onClick();
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(lastRollbackCall, { agentKey: "kadan", siteId: "site-1", target: { version_id: "ver-1" } });
  assert.equal(updatedSites.length, 1);
  assert.equal(updatedSites[0].current_version_id, "ver-1");
  assert.equal(state[PREVIEW_VERSION_ID], null);
});

test("Ask agent to edit hands the site to the callback and Delete uses ConfirmDialog", async () => {
  const edited = [];
  const deleted = [];
  render({
    onAskAgentToEdit: (target) => edited.push(target),
    onSiteDeleted: (target) => deleted.push(target),
  });

  const editBtn = find("Button").find((b) => textOf(b).includes("Ask Mi to edit"));
  assert.ok(editBtn);
  editBtn.props.onClick();
  assert.deepEqual(edited, [site]);

  const deleteBtn = elements.find((el) => el.props?.["aria-label"] === "Delete Habit Tracker");
  assert.ok(deleteBtn);
  assert.equal(deleteBtn.props.title, "Delete Habit Tracker");
  deleteBtn.props.onClick();
  assert.equal(state[CONFIRM_DELETE], true);

  render({
    onAskAgentToEdit: (target) => edited.push(target),
    onSiteDeleted: (target) => deleted.push(target),
  });
  const [dialog] = find("ConfirmDialog");
  assert.ok(dialog);
  assert.equal(dialog.props.title, 'Delete "Habit Tracker"?');
  await dialog.props.onConfirm();
  assert.deepEqual(lastDeleteCall, { agentKey: "kadan", siteId: "site-1" });
  assert.deepEqual(deleted, [site]);
});
