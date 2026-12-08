import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { setAgentApiTarget } from "./api.ts";
import {
  buildCreateSitePrompt,
  buildEditSitePrompt,
  buildSiteLocalUrl,
  buildSiteOpenUrl,
  buildSiteTailscaleUrl,
  createSiteSession,
  deleteAgentSite,
  filterSites,
  listAgentSites,
  listSiteVersions,
  resolveSiteContentUrl,
  rollbackSite,
  siteHue,
  siteStateBaseUrl,
  siteSummaryText,
  siteUpdatedLabel,
  siteVersionLabel,
  sortSites,
} from "./sites.ts";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  setAgentApiTarget({ kind: "default" });
});

function makeRemoteStatus(overrides = {}) {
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
      ...(overrides.tailscale ?? {}),
    },
    saved: {
      public_url: null,
      tailnet_url: "https://home-pc.tail1234.ts.net",
      provider: "tailscale",
      tailscale_serve_enabled: true,
      tailscale_funnel_enabled: false,
      updated_at: "2026-12-07T00:00:00Z",
      ...(overrides.saved ?? {}),
    },
  };
}

function makeSite(overrides = {}) {
  return {
    id: "site-1",
    agent_key: "kadan",
    slug: "habit-tracker",
    title: "Habit Tracker",
    description: "Daily check-ins and streaks",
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
    state_revision: 4,
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-07T15:00:00Z",
    ...overrides,
  };
}

test("Sites API helpers hit the exact Kadan management, session, version, and rollback endpoints", async () => {
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : undefined });
    if (String(url).endsWith("/sites/site-1") && init.method === "DELETE") {
      return { ok: true, status: 204, json: async () => undefined };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };

  await listAgentSites("my agent", "habit");
  await listSiteVersions("my agent", "site-1");
  await rollbackSite("my agent", "site-1", { version_id: "ver-1" });
  await createSiteSession("site-1");
  await createSiteSession("site-1", { version_id: "ver-1", ttl_seconds: 600 });
  await deleteAgentSite("my agent", "site-1");

  assert.deepEqual(calls, [
    { url: "/kadan/api/agents/my%20agent/sites?q=habit", method: "GET", body: undefined },
    { url: "/kadan/api/agents/my%20agent/sites/site-1/versions", method: "GET", body: undefined },
    { url: "/kadan/api/agents/my%20agent/sites/site-1/rollback", method: "POST", body: { version_id: "ver-1" } },
    { url: "/kadan/api/sites/site-1/session", method: "POST", body: {} },
    { url: "/kadan/api/sites/site-1/session", method: "POST", body: { version_id: "ver-1", ttl_seconds: 600 } },
    { url: "/kadan/api/agents/my%20agent/sites/site-1", method: "DELETE", body: undefined },
  ]);
});

test("session, state base, and content URLs respect default, local, and relay targets", async () => {
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method ?? "GET" });
    return { ok: true, status: 201, json: async () => ({ token: "kdn_site_abc" }) };
  };

  assert.equal(siteStateBaseUrl("site-1", "kadan", { kind: "default" }), "/kadan/api/sites/site-1/state");
  assert.equal(
    siteStateBaseUrl("site-1", "kadan", { kind: "local" }),
    "/__kadan_local__/kadan/api/agents/kadan/sites/site-1/state",
  );
  assert.equal(
    siteStateBaseUrl("site-1", "kadan", { kind: "relay", machineId: "m-1" }),
    "/kadan/api/network/agents/m-1/relay/kadan/api/agents/kadan/sites/site-1/state",
  );

  assert.equal(
    resolveSiteContentUrl("/kadan/api/sites/content/kdn_site_tok/habits/", { kind: "default" }),
    "/kadan/api/sites/content/kdn_site_tok/habits/",
  );
  assert.equal(
    resolveSiteContentUrl("/kadan/api/sites/content/kdn_site_tok/habits/", { kind: "local" }),
    "/__kadan_local__/kadan/api/sites/content/kdn_site_tok/habits/",
  );
  assert.equal(
    resolveSiteContentUrl("/kadan/api/sites/content/kdn_site_tok/habits/", { kind: "relay", machineId: "m-1" }),
    "/kadan/api/network/agents/m-1/relay/kadan/api/sites/content/kdn_site_tok/habits/",
  );

  await createSiteSession("site-1", undefined, "kadan", { kind: "local" });
  assert.equal(calls[0].url, "/__kadan_local__/kadan/api/agents/kadan/sites/site-1/session");
});

test("Tailscale URL helper returns private https://<machine>.ts.net/sites/<slug>/ only when sharing is active", () => {
  assert.equal(
    buildSiteTailscaleUrl("habit-tracker", makeRemoteStatus()),
    "https://home-pc.tail1234.ts.net/sites/habit-tracker/",
  );
  assert.equal(
    buildSiteTailscaleUrl(
      "habit-tracker",
      makeRemoteStatus({ tailscale: { https_url: null, dns_name: "desk.tail99.ts.net." } }),
    ),
    "https://desk.tail99.ts.net/sites/habit-tracker/",
  );
  assert.equal(
    buildSiteTailscaleUrl(
      "habit-tracker",
      makeRemoteStatus({ tailscale: { serve_enabled: false, funnel_enabled: false } }),
    ),
    null,
  );
  assert.equal(
    buildSiteTailscaleUrl(
      "habit-tracker",
      makeRemoteStatus({ tailscale: { state: "stopped" } }),
    ),
    null,
  );
  assert.equal(
    buildSiteTailscaleUrl("habit-tracker", null, "https://phone-host.tail1.ts.net"),
    "https://phone-host.tail1.ts.net/sites/habit-tracker/",
  );
  assert.equal(buildSiteTailscaleUrl("habit-tracker", null, "http://127.0.0.1:8000"), null);
});

test("open and local shell URLs normalize slug paths cleanly", () => {
  assert.equal(buildSiteOpenUrl("habit-tracker"), "/sites/habit-tracker/");
  assert.equal(buildSiteOpenUrl("habit-tracker", "/sites/habit-tracker/"), "/sites/habit-tracker/");
  assert.equal(buildSiteOpenUrl("habit-tracker", "https://evil.example/"), "/sites/habit-tracker/");
  assert.equal(
    buildSiteLocalUrl("habit-tracker", "http://127.0.0.1:8000/"),
    "http://127.0.0.1:8000/sites/habit-tracker/",
  );
});

test("gallery helpers sort newest first, filter across metadata, and format labels in plain language", () => {
  const older = makeSite({
    id: "site-a",
    slug: "meal-plan",
    title: "Meal Planner",
    description: "",
    current_version: { ...makeSite().current_version, version_number: 1, summary: "Weekly dinners" },
    updated_at: "2026-12-06T12:00:00Z",
  });
  const newer = makeSite({ id: "site-b", updated_at: "2026-12-07T16:00:00Z" });
  const draft = makeSite({ id: "site-c", slug: "wip", title: "Draft App", current_version_id: null, current_version: null });

  assert.deepEqual(sortSites([older, newer]).map((s) => s.id), ["site-b", "site-a"]);
  assert.deepEqual(filterSites([older, newer], "dinners").map((s) => s.id), ["site-a"]);
  assert.deepEqual(filterSites([older, newer], "habit").map((s) => s.id), ["site-b"]);
  assert.deepEqual(filterSites([older, newer], "missing"), []);

  assert.equal(siteSummaryText(newer), "Daily check-ins and streaks");
  assert.equal(siteSummaryText(older), "Weekly dinners");
  assert.equal(siteVersionLabel(newer), "2 versions");
  assert.equal(siteVersionLabel(older), "1 version");
  assert.equal(siteVersionLabel(draft), "Not published yet");
  assert.equal(siteHue("habit-tracker"), siteHue("habit-tracker"));
  assert.match(siteUpdatedLabel("2026-12-07T16:00:00Z", new Date("2026-12-07T17:00:00Z")), /^Updated today,/);
  assert.equal(siteUpdatedLabel("2026-12-06T12:00:00Z", new Date("2026-12-07T17:00:00Z")), "Updated yesterday");
  assert.equal(
    buildEditSitePrompt(newer),
    'Please update my "Habit Tracker" site (/sites/habit-tracker/): ',
  );
  assert.equal(buildCreateSitePrompt(), "Build me a site for ");
});
