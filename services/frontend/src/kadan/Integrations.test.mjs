import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import ts from "typescript";
import { runInNewContext } from "node:vm";

const integrationsSource = ts.transpileModule(
  readFileSync(new URL("./integrations.ts", import.meta.url), "utf8"),
  { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } },
).outputText;

function loadHelpers() {
  const exports = {};
  runInNewContext(integrationsSource, { exports });
  return exports;
}

test("statusLabel reflects off, connected, error, and disconnected states", () => {
  const { statusLabel } = loadHelpers();
  assert.equal(statusLabel({ enabled: false, status: "connected" }), "Off");
  assert.equal(statusLabel({ enabled: true, status: "connected" }), "Connected");
  assert.equal(statusLabel({ enabled: true, status: "error" }), "Needs attention");
  assert.equal(statusLabel({ enabled: true, status: "disconnected" }), "Not connected");
});

test("toggleGroupTools pins only discovered tools and cleanly unpins a group", () => {
  const { toggleGroupTools } = loadHelpers();
  const available = [
    { name: "t3_thread_launch" },
    { name: "pull_request_list" },
    { name: "ci_logs" },
  ];
  const enabled = toggleGroupTools(
    ["t3_thread_launch"],
    available,
    ["pull_request_list", "pull_request_read", "ci_logs"],
    true,
  );
  assert.deepEqual(enabled, ["t3_thread_launch", "pull_request_list", "ci_logs"]);

  const disabled = toggleGroupTools(
    enabled,
    available,
    ["pull_request_list", "pull_request_read", "ci_logs"],
    false,
  );
  assert.deepEqual(disabled, ["t3_thread_launch"]);
});

test("toolCount reads correctly for one tool and for several", () => {
  const { toolCount } = loadHelpers();
  assert.equal(toolCount(0), "0 tools");
  assert.equal(toolCount(1), "1 tool");
  assert.equal(toolCount(12), "12 tools");
});

test("toolSummary prefers the description and never shows a raw id when it can help it", () => {
  const { toolSummary } = loadHelpers();
  assert.equal(toolSummary({ name: "t3_thread_launch", description: "  Start a task.  " }), "Start a task.");
  assert.equal(toolSummary({ name: "t3_thread_launch", description: "" }), "T3 thread launch");
  assert.equal(toolSummary({ name: "list-issues.v2", description: " " }), "List issues v2");
});

test("mainAction picks one main button for each plugin state", () => {
  const { mainAction } = loadHelpers();
  assert.equal(mainAction({ status: "disconnected", auth_type: "oauth", app_url: null }), "sign_in");
  assert.equal(mainAction({ status: "error", auth_type: "oauth", app_url: "https://app" }), "sign_in");
  assert.equal(mainAction({ status: "disconnected", auth_type: "bearer", app_url: null }), "connect");
  assert.equal(mainAction({ status: "error", auth_type: "none", app_url: null }), "connect");
  assert.equal(mainAction({ status: "connected", auth_type: "oauth", app_url: "https://app" }), "open");
  assert.equal(mainAction({ status: "connected", auth_type: "oauth", app_url: null }), null);
});

test("connectProblem offers signing in again only for browser sign-in and names the app otherwise", () => {
  const { connectProblem } = loadHelpers();
  assert.equal(connectProblem({ auth_type: "oauth" }), "Couldn't connect.");
  assert.equal(connectProblem({ name: "Linear", auth_type: "bearer" }), "Can't connect to Linear.");
  assert.equal(connectProblem({ name: "Linear", auth_type: "none" }), "Can't connect to Linear.");
});

test("showSearch hides the search box while the catalog is small", () => {
  const { showSearch, SEARCH_MIN_ENTRIES } = loadHelpers();
  assert.equal(showSearch(2, ""), false);
  assert.equal(showSearch(SEARCH_MIN_ENTRIES - 1, "  "), false);
  assert.equal(showSearch(SEARCH_MIN_ENTRIES, ""), true);
  assert.equal(showSearch(2, "lin"), true);
});

test("recommendedPinned turns on only the recommended group's offered tools", () => {
  const { recommendedPinned, usesRecommended } = loadHelpers();
  const available = [{ name: "t3_thread_launch" }, { name: "t3_thread_send" }, { name: "ci_logs" }];
  const recommended = recommendedPinned(available);
  assert.deepEqual([...recommended], ["t3_thread_launch", "t3_thread_send"]);
  assert.equal(usesRecommended(["t3_thread_send", "t3_thread_launch"], available), true);
  assert.equal(usesRecommended(["t3_thread_launch"], available), false);
  assert.equal(usesRecommended([...recommended, "ci_logs"], available), false);
});
