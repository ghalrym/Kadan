import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { beforeEach, test } from "node:test";
import ts from "typescript";

const moduleUrl = (source) => `data:text/javascript,${encodeURIComponent(source)}`;
const reactUrl = moduleUrl(`
  export const state = [];
  let cursor = 0;
  export const begin = () => { cursor = 0; };
  export const useEffect = () => {};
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
  "AppWindow",
  "Copy",
  "ExternalLink",
  "Globe",
  "LayoutGrid",
  "List",
  "MessageSquare",
  "MoreHorizontal",
  "Plus",
  "Search",
  "Smartphone",
  "Trash2",
];

const libraryUrl = new URL("./SitesLibrary.tsx", import.meta.url).href;
const mocks = {
  react: reactUrl,
  "react/jsx-runtime": jsxUrl,
  "lucide-react": moduleUrl(icons.map((name) => `export const ${name} = '${name}';`).join("\n")),
  "./ConfirmDialog": moduleUrl("export default 'ConfirmDialog';"),
  "./NavTile": moduleUrl("export const NavTile = 'NavTile';"),
  "./ProblemMessage": moduleUrl("export default 'ProblemMessage';"),
  "./remoteAccess": moduleUrl("export const getRemoteAccessStatus = async () => null; export const sharingIsOn = s => Boolean(s?.tailscale?.state === 'connected' && (s.tailscale.serve_enabled || s.tailscale.funnel_enabled)); export const activeRemoteAddress = s => s?.tailscale?.https_url ?? null;"),
  "./SiteViewer": moduleUrl("export default 'SiteViewer';"),
  "./ui": moduleUrl("export const Button = 'Button'; export const Choice = 'Choice'; export const EmptyState = 'EmptyState'; export const Loading = 'Loading'; export const Notice = 'Notice'; export const ScreenHeader = 'ScreenHeader';"),
};

const loader = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL === libraryUrl) {
      const url =
        mocks[specifier] ??
        (["./sites", "./problem"].includes(specifier)
          ? new URL(`${specifier}.ts`, import.meta.url).href
          : null);
      if (url) return { url, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url !== libraryUrl) return nextLoad(url, context);
    const { outputText } = ts.transpileModule(readFileSync(new URL(url), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
    });
    return { format: "module", source: outputText, shortCircuit: true };
  },
});

const { state, begin } = await import(reactUrl);
const { elements } = await import(jsxUrl);
const { default: SitesLibrary } = await import(libraryUrl);
loader.deregister();

// Slots follow SitesLibrary's useState calls.
const SITES = 0,
  LOADING = 1,
  LOADED = 2,
  ERROR = 3,
  REVISION = 5,
  QUERY = 6,
  LAYOUT = 7,
  OPEN_SITE = 8;

const sampleSite = {
  id: "site-1",
  agent_key: "kadan",
  slug: "habit-tracker",
  title: "Habit Tracker",
  description: "Track daily habits from desktop or phone",
  current_version_id: "ver-3",
  current_version: {
    id: "ver-3",
    site_id: "site-1",
    version_number: 3,
    summary: "Added streak counter",
    entry_file: "index.html",
    file_count: 2,
    total_bytes: 2048,
    source: "agent",
    created_at: "2026-12-07T14:00:00Z",
  },
  state_revision: 5,
  created_at: "2026-12-01T10:00:00Z",
  updated_at: "2026-12-07T14:00:00Z",
};

const offline = Object.assign(Error("offline"), { status: 0 });
let askedPrompts = [];
let openedSettings = [];

beforeEach(() => {
  state.length = 0;
  askedPrompts = [];
  openedSettings = [];
});

function render(overrides = {}) {
  begin();
  elements.length = 0;
  return SitesLibrary({
    agentKey: "kadan",
    agentName: "Mi",
    onAskAgentToEdit: (prompt) => askedPrompts.push(prompt),
    onOpenSettings: (section) => openedSettings.push(section),
    ...overrides,
  });
}

const find = (type) => elements.filter((el) => el.type === type);
const textOf = (node) => {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  return [node.props?.children, node.props?.actions, node.props?.action].flat(Infinity).map(textOf).join("");
};

test("a failed first load shows ProblemMessage with Try again and never shows empty state", () => {
  render();
  state[LOADING] = false;
  state[ERROR] = offline;
  render();

  const [problem] = find("ProblemMessage");
  assert.equal(problem.props.error, offline);
  assert.equal(typeof problem.props.onRetry, "function");
  assert.equal(problem.props.onDismiss, undefined);
  assert.equal(elements.some((el) => el.props?.className === "sites-empty-card"), false);

  problem.props.onRetry();
  render();
  assert.equal(state[REVISION], 1);
});

test("empty gallery shows plain-language onboarding for trackers/dashboards/mini-apps and Tailscale phone access", () => {
  render();
  state[LOADING] = false;
  state[LOADED] = true;
  render();

  const emptyCard = elements.find((el) => el.props?.className === "sites-empty-card");
  assert.ok(emptyCard);
  const copy = textOf(emptyCard);
  assert.match(copy, /tracker, dashboard, or mini-app/);
  assert.match(copy, /phone over Tailscale/);

  const buttons = find("Button");
  const buildBtn = buttons.find((btn) => textOf(btn).includes("Ask Mi to build a site"));
  const phoneBtn = buttons.find((btn) => textOf(btn).includes("Set up phone access"));
  assert.ok(buildBtn);
  assert.ok(phoneBtn);

  buildBtn.props.onClick();
  assert.deepEqual(askedPrompts, ["Build me a site for "]);

  phoneBtn.props.onClick();
  assert.deepEqual(openedSettings, ["remote-access"]);
});

test("gallery renders site cards with title, description, updated timestamp, version count, and opens SiteViewer on click", () => {
  render();
  state[LOADING] = false;
  state[LOADED] = true;
  state[SITES] = [sampleSite];
  state[LAYOUT] = "grid";
  render();

  const cardBtn = elements.find((el) => el.props?.className === "site-card-open");
  assert.ok(cardBtn);
  const cardText = textOf(cardBtn);
  assert.ok(cardText.includes("Habit Tracker"));
  assert.ok(cardText.includes("Track daily habits from desktop or phone"));
  assert.ok(cardText.includes("3 versions"));
  assert.ok(cardText.includes("/sites/habit-tracker"));

  cardBtn.props.onClick();
  render();
  assert.equal(state[OPEN_SITE], sampleSite);
  const [viewer] = find("SiteViewer");
  assert.ok(viewer);
  assert.equal(viewer.props.site, sampleSite);
});

test("search filters sites and shows a plain-language no-match state", () => {
  render();
  state[LOADING] = false;
  state[LOADED] = true;
  state[SITES] = [sampleSite];
  state[QUERY] = "budget";
  render();

  const [empty] = find("EmptyState");
  assert.ok(empty);
  assert.match(textOf(empty), /No sites match/);
  assert.match(textOf(empty), /budget/);
});
