import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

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

test("api dispatches kadan:auth-required on 401 auth_required", async () => {
  const dispatched = [];
  const win = {
    dispatchEvent(event) {
      dispatched.push(event.type);
    },
  };
  class FakeCustomEvent {
    constructor(type) {
      this.type = type;
    }
  }
  const { api, ApiError } = loadTs(
    "./api.ts",
    {},
    {
      window: win,
      CustomEvent: FakeCustomEvent,
      FormData: class FormData {},
      fetch: async () => ({
        ok: false,
        status: 401,
        json: async () => ({
          detail: "Sign in with your Kadan owner password to continue.",
          code: "auth_required",
        }),
      }),
    },
  );

  await assert.rejects(
    () => api("/agents"),
    (err) =>
      err instanceof ApiError &&
      err.status === 401 &&
      err.code === "auth_required",
  );
  assert.deepEqual(dispatched, ["kadan:auth-required"]);
});

test("auth helpers call the expected owner auth endpoints and emit auth-changed", async () => {
  const calls = [];
  const dispatched = [];
  const auth = loadTs(
    "./auth.ts",
    {
      "./api": {
        api: async (path, body, method) => {
          calls.push({ path, body, method });
          if (path === "/auth/sessions") return [];
          return {
            configured: true,
            authenticated: true,
            is_local: false,
            can_setup: false,
            session_id: "sid-1",
            password_updated_at: "2026-11-28T00:00:00Z",
          };
        },
      },
    },
    {
      window: {
        dispatchEvent(event) {
          dispatched.push(event.type);
        },
      },
      CustomEvent: class CustomEvent {
        constructor(type) {
          this.type = type;
        }
      },
    },
  );

  await auth.getAuthStatus();
  await auth.setupOwnerPassword("secret-pass-1");
  await auth.loginOwner("secret-pass-1");
  await auth.changeOwnerPassword({
    current_password: "secret-pass-1",
    new_password: "secret-pass-2",
    revoke_other_sessions: true,
  });
  await auth.listOwnerSessions();
  await auth.revokeOwnerSession("sid-2");
  await auth.revokeAllOwnerSessions(true);
  await auth.logoutOwner();
  await auth.deleteOwnerPassword();

  assert.deepEqual(
    calls.map((c) => [c.method ?? "GET", c.path]),
    [
      ["GET", "/auth/status"],
      ["POST", "/auth/setup"],
      ["POST", "/auth/login"],
      ["POST", "/auth/password"],
      ["GET", "/auth/sessions"],
      ["DELETE", "/auth/sessions/sid-2"],
      ["DELETE", "/auth/sessions?keep_current=true"],
      ["POST", "/auth/logout"],
      ["DELETE", "/auth/password"],
    ],
  );
  assert.equal(
    dispatched.filter((e) => e === "kadan:auth-changed").length,
    5,
  );
});

test("password problems get plain wording instead of the generic sign-in sentence", () => {
  const { describePasswordProblem } = loadTs("./auth.ts", { "./api": {} });
  const wrong = Object.assign(new Error("Incorrect password. Try again."), { status: 401, code: "invalid_credentials" });
  assert.deepEqual(JSON.parse(JSON.stringify(describePasswordProblem(wrong))), {
    message: "Wrong Kadan password.", detail: "Incorrect password. Try again.",
  });
  const limited = Object.assign(new Error("Too many"), { status: 429, code: "rate_limited" });
  assert.equal(describePasswordProblem(limited).message, "Too many sign-in attempts. Wait a few minutes, then try again.");
  const other = Object.assign(new Error("boom"), { status: 500 });
  assert.equal(describePasswordProblem(other), other);
});

test("device lines and sign-out notices read plainly", () => {
  const auth = loadTs("./auth.ts");
  assert.match(auth.lastActiveLabel({ last_used_at: "2026-11-30T10:00:00Z" }), /^Last active /);
  assert.equal(auth.lastActiveLabel({ last_used_at: "not a date" }), "");
  assert.equal(auth.signedOutLabel(0), "No other devices were signed in.");
  assert.equal(auth.signedOutLabel(0, true), "No devices were signed in.");
  assert.equal(auth.signedOutLabel(1), "Signed out 1 device.");
  assert.equal(auth.signedOutLabel(3), "Signed out 3 devices.");
});

test("the sign-in screen says Kadan password and Change computer", async () => {
  const React = (await import("react")).default;
  const jsxRuntime = await import("react/jsx-runtime");
  const { renderToStaticMarkup } = await import("react-dom/server");
  const icons = new Proxy({}, { get: () => () => null });
  const { default: OwnerSignIn } = loadTs("./OwnerSignIn.tsx", {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "lucide-react": icons,
    "./auth": loadTs("./auth.ts"),
    "./ProblemMessage": { default: () => null, ProblemDetails: () => null },
    "./desktop": { isDesktopApp: () => true },
    "./ServerSettings": { default: () => null },
  });
  // Visible text only: class names keep their old "owner-auth" prefix.
  const render = (mode) => renderToStaticMarkup(
    React.createElement(OwnerSignIn, { mode, onAuthenticated() {}, onRetry() {} }),
  ).replace(/<[^>]*>/g, " ");
  const signin = render("signin");
  assert.match(signin, /Kadan password/);
  assert.match(signin, /Change computer/);
  assert.doesNotMatch(signin, /owner|Change server/i);
  const setup = render("not_configured");
  assert.match(setup, /Create a Kadan password first/);
  assert.match(setup, /Access from other devices/);
  assert.match(setup, /Check now/);
  assert.doesNotMatch(setup, /owner|Remote access/i);
  assert.match(render("connecting"), /Change computer/);

  const withContinue = renderToStaticMarkup(
    React.createElement(OwnerSignIn, {
      mode: "signin",
      onAuthenticated() {},
      onRetry() {},
      onContinueOffline() {},
    }),
  ).replace(/<[^>]*>/g, " ");
  assert.match(withContinue, /Continue to Tasks/);
});

test("OwnerAuthGate enters offline Tasks mode in desktop app when disconnected, while browser stays gated", async () => {
  const settle = () => new Promise(resolve => setImmediate(resolve));
  function runGate({ desktopMode, connection, authStatus }) {
    const slots = [];
    const effects = [];
    let cursor = 0;
    let tree;
    const jsx = (type, props) => ({ type, props });
    const react = {
      useState(initial) {
        const idx = cursor++;
        if (!(idx in slots)) slots[idx] = typeof initial === "function" ? initial() : initial;
        return [slots[idx], next => {
          slots[idx] = typeof next === "function" ? next(slots[idx]) : next;
        }];
      },
      useRef(initial) {
        const idx = cursor++;
        return slots[idx] ??= { current: initial };
      },
      useCallback(fn) { return fn; },
      useMemo(fn) { return fn(); },
      useEffect(effect, deps) {
        const idx = cursor++;
        const prev = slots[idx];
        if (!prev || deps.some((v, i) => v !== prev.deps[i])) {
          const slot = slots[idx] = { deps };
          effects.push(() => { prev?.cleanup?.(); slot.cleanup = effect(); });
        }
      },
    };
    const { default: OwnerAuthGate } = loadTs(
      "./OwnerAuthGate.tsx",
      {
        react,
        "react/jsx-runtime": { jsx, jsxs: jsx },
        "./api": { ApiError: class ApiError extends Error {} },
        "./auth": {
          AUTH_CHANGED_EVENT: "kadan:auth-changed",
          AUTH_REQUIRED_EVENT: "kadan:auth-required",
          getAuthStatus: async () => {
            if (authStatus instanceof Error) throw authStatus;
            return authStatus;
          },
        },
        "./desktop": {
          isDesktopApp: () => desktopMode,
          getDesktopConnection: async () => connection,
        },
        "./OwnerSignIn": { default: "OwnerSignIn" },
        "./serverConnection": {
          ServerConnectionContext: { Provider: "ServerConnectionProvider" },
        },
      },
      {
        window: { addEventListener() {}, removeEventListener() {} },
        setTimeout: () => 0,
        clearTimeout() {},
        setInterval: () => 0,
        clearInterval() {},
      },
    );
    const render = () => {
      cursor = 0;
      tree = OwnerAuthGate({ children: { type: "App", props: {} } });
      effects.splice(0).forEach(fn => fn());
      return tree;
    };
    return { render };
  }

  // Desktop app + disconnected server -> renders App immediately with disconnected context.
  const desktopGate = runGate({
    desktopMode: true,
    connection: {
      mode: "connect",
      active_host: "http://gpu:8000",
      server_state: "disconnected",
      detail: "connection refused",
      work_local_ready: true,
      local_active_runs: 0,
      dirty_sync_pending: false,
    },
    authStatus: new Error("Failed to fetch"),
  });
  desktopGate.render();
  await settle();
  const desktopTree = desktopGate.render();
  assert.equal(desktopTree.type, "ServerConnectionProvider");
  assert.equal(desktopTree.props.value.state, "disconnected");
  assert.equal(desktopTree.props.value.workLocalReady, true);

  // Remote browser + unreachable server -> still gated on OwnerSignIn.
  const browserGate = runGate({
    desktopMode: false,
    connection: null,
    authStatus: new Error("Failed to fetch"),
  });
  browserGate.render();
  await settle();
  const browserTree = browserGate.render();
  assert.equal(browserTree.type, "OwnerSignIn");
  assert.equal(browserTree.props.mode, "connecting");
  assert.equal(browserTree.props.onContinueOffline, undefined);
});

test("kadan://pair URIs round-trip host name, Tailscale/LAN URLs, and pairing code", () => {
  const desktop = loadTs("./desktop.ts", { "./api": { ApiError: class ApiError extends Error {} } }, { URLSearchParams });
  const uri = desktop.buildKadanPairUri({
    hostName: "Living Room PC",
    tailscaleUrl: "https://living-room.tail123.ts.net",
    lanUrl: "http://192.168.1.40:8000",
    code: "abc123SECRET",
  });
  assert.match(uri, /^kadan:\/\/pair\?/);
  const parsed = desktop.parseKadanPairUri(uri);
  assert.deepEqual(JSON.parse(JSON.stringify(parsed)), {
    hostName: "Living Room PC",
    tailscaleUrl: "https://living-room.tail123.ts.net",
    lanUrl: "http://192.168.1.40:8000",
    code: "abc123SECRET",
  });
  assert.equal(desktop.parseKadanPairUri("https://example.com"), null);
  assert.equal(desktop.parseKadanPairUri("kadan://pair?v=1&c=onlycode"), null);
});

test("mobile client capabilities disable desktop host/Work features while keeping connection switching", () => {
  const desktop = loadTs(
    "./desktop.ts",
    { "./api": { ApiError: class ApiError extends Error {} } },
    { window: { __KADAN_CLIENT__: { platform: "mobile", os: "ios" } } },
  );
  assert.equal(desktop.isMobileApp(), true);
  assert.equal(desktop.isDesktopApp(), false);
  assert.equal(desktop.canManageConnections(), true);
  assert.equal(desktop.getClientCapabilities().canHost, false);
  assert.equal(desktop.getClientCapabilities().canRunWork, false);
  assert.equal(desktop.getClientCapabilities().canSelfUpdate, false);
});
