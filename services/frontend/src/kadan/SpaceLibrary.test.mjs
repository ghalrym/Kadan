import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { beforeEach, test } from "node:test";
import ts from "typescript";

const moduleUrl = (source) => `data:text/javascript,${encodeURIComponent(source)}`;
// Run SpaceLibrary's function with state replaced. Effects are disabled: no requests or timers.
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
const icons = ["ChevronDown", "ChevronRight", "Download", "ExternalLink", "FileText", "Folder", "FolderInput",
  "FolderPlus", "LayoutGrid", "List", "MoreHorizontal", "Pencil", "Pin", "PinOff", "Plus", "Search", "Trash2",
  "Upload", "User"];
const libraryUrl = new URL("./SpaceLibrary.tsx", import.meta.url).href;
const mocks = {
  react: reactUrl,
  "react/jsx-runtime": jsxUrl,
  "lucide-react": moduleUrl(icons.map((name) => `export const ${name} = '${name}';`).join("\n")),
  "./api": moduleUrl("export const agentPath = key => '/agents/' + key; export const resolveKadanApiUrl = path => '/kadan/api' + path; export const api = () => { throw Error('Unexpected request'); };"),
  "./uuid": moduleUrl("export const randomUuid = () => 'uuid';"),
  "./SpaceItemView": moduleUrl("export default 'SpaceItemView';"),
  "./SpaceIcon": moduleUrl("export const ItemIcon = 'ItemIcon'; export const contentUrl = () => '';"),
  "./ProblemMessage": moduleUrl("export default 'ProblemMessage';"),
  "./ui": moduleUrl("export const Button = 'Button'; export const Choice = 'Choice'; export const EmptyState = 'EmptyState'; export const Loading = 'Loading'; export const Notice = 'Notice';"),
};
const loader = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL === libraryUrl) {
      const url = mocks[specifier] ?? (["./spaceItems", "./problem"].includes(specifier) ? new URL(`${specifier}.ts`, import.meta.url).href : null);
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
const { default: SpaceLibrary } = await import(libraryUrl);
loader.deregister();

// Slots follow SpaceLibrary's useState calls.
const ITEMS = 0, LOADING = 2, ERROR = 3, REVISION = 5, LOADED = 19;
const page = {
  id: "plan", type: "page", title: "Plan", parent_id: null, pinned: false, filename: null, media_type: null,
  size_bytes: null, version: 1, created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:00Z", deleted_at: null,
};
const offline = Object.assign(Error("offline"), { status: 0 });

beforeEach(() => {
  state.length = 0;
});
function render() {
  begin();
  elements.length = 0;
  SpaceLibrary({ agentKey: "agent" });
}
const find = (type) => elements.filter((element) => element.type === type);
const text = (element) => [element.props.children].flat(Infinity).filter((part) => typeof part === "string").join("");
const newPageButtons = () => find("Button").filter((button) => text(button).includes("New page"));
const nothingHere = () => elements.some((element) => element.props?.className === "panel-hint");

test("a failed first load shows the problem with Try again and no empty Space", () => {
  render();
  state[LOADING] = false;
  state[ERROR] = offline;
  render();
  const [problem] = find("ProblemMessage");
  assert.equal(problem.props.error, offline);
  assert.equal(typeof problem.props.onRetry, "function", "Try again is offered");
  assert.equal(problem.props.onDismiss, undefined, "the problem cannot be closed into a blank page");
  assert.equal(find("EmptyState").length, 0);
  assert.equal(newPageButtons().length, 0);
  assert.equal(nothingHere(), false);
  problem.props.onRetry();
  render();
  assert.equal(state[REVISION], 1, "Try again loads Space again");
});

test("an empty Space that loaded fine shows the empty state with New page", () => {
  render();
  state[LOADING] = false;
  state[LOADED] = true;
  render();
  assert.equal(find("EmptyState").length, 1);
  assert.equal(newPageButtons().length, 1);
  assert.equal(nothingHere(), true);
});

test("a later failed check keeps the list that already loaded", () => {
  render();
  state[LOADING] = false;
  state[LOADED] = true;
  state[ITEMS] = [page];
  state[ERROR] = offline;
  render();
  assert.equal(find("ProblemMessage")[0].props.error, offline);
  assert.equal(typeof find("ProblemMessage")[0].props.onDismiss, "function");
  assert.equal(find("EmptyState").length, 0);
  assert.ok(elements.some((element) => element.props?.className === "item-list"));
});
