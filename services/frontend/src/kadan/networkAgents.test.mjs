import assert from "node:assert/strict";
import test from "node:test";
import { resolveKadanApiUrl, resolveTsuchiApiUrl, setAgentApiTarget } from "./api.ts";
import {
  agentApiTargetForMachine,
  hikariBaseForMachine,
} from "./networkAgents.ts";

const HOST_ID = "11111111-1111-4111-8111-111111111111";
const LAPTOP_ID = "22222222-2222-4222-8222-222222222222";
const STUDIO_ID = "33333333-3333-4333-8333-333333333333";

function sampleAgents() {
  const now = "2026-12-04T12:00:00Z";
  return [
    {
      machine_id: HOST_ID,
      computer_name: "Home Server",
      role: "host",
      agent_enabled: true,
      display_name: "Kadan Agent",
      effective_display_name: "Kadan Agent (Home Server)",
      online: true,
      last_seen_at: now,
      model_readiness: "ready",
      pet_id: null,
      pet_name: null,
      pet_hash: null,
      has_cached_pet: false,
      pet_url: null,
      last_agent_seq: 4,
      message_count: 4,
      queued_count: 0,
      group_chat_participant_id: null,
      version: 1,
      created_at: now,
      updated_at: now,
    },
    {
      machine_id: LAPTOP_ID,
      computer_name: "Work Laptop",
      role: "remote",
      agent_enabled: true,
      display_name: "Kadan Agent",
      effective_display_name: "Kadan Agent (Work Laptop)",
      online: true,
      last_seen_at: now,
      model_readiness: "ready",
      pet_id: null,
      pet_name: null,
      pet_hash: null,
      has_cached_pet: false,
      pet_url: null,
      last_agent_seq: 2,
      message_count: 2,
      queued_count: 1,
      group_chat_participant_id: null,
      version: 1,
      created_at: now,
      updated_at: now,
    },
    {
      machine_id: STUDIO_ID,
      computer_name: "Studio PC",
      role: "remote",
      agent_enabled: true,
      display_name: "Studio",
      effective_display_name: "Studio",
      online: false,
      last_seen_at: now,
      model_readiness: "unknown",
      pet_id: null,
      pet_name: null,
      pet_hash: null,
      has_cached_pet: false,
      pet_url: null,
      last_agent_seq: 1,
      message_count: 1,
      queued_count: 0,
      group_chat_participant_id: null,
      version: 1,
      created_at: now,
      updated_at: now,
    },
  ];
}

test("resolveKadanApiUrl scopes agent, Space, Routines, and Plugins paths while keeping Server paths on /kadan/api", () => {
  assert.equal(resolveKadanApiUrl("/agents/kadan/space/items", { kind: "default" }), "/kadan/api/agents/kadan/space/items");
  assert.equal(resolveKadanApiUrl("/agents/kadan/space/items", { kind: "local" }), "/__kadan_local__/kadan/api/agents/kadan/space/items");
  assert.equal(resolveKadanApiUrl("/mcp/servers", { kind: "local" }), "/__kadan_local__/kadan/api/mcp/servers");
  assert.equal(
    resolveKadanApiUrl("/agents/kadan/routines", { kind: "relay", machineId: STUDIO_ID }),
    `/kadan/api/network/agents/${STUDIO_ID}/relay/kadan/api/agents/kadan/routines`,
  );

  // Server-owned paths never route to local loopback or remote relay
  assert.equal(resolveKadanApiUrl("/group-chat", { kind: "local" }), "/kadan/api/group-chat");
  assert.equal(resolveKadanApiUrl("/work/threads", { kind: "relay", machineId: STUDIO_ID }), "/kadan/api/work/threads");
  assert.equal(resolveKadanApiUrl("/network/agents", { kind: "local" }), "/kadan/api/network/agents");
  assert.equal(resolveKadanApiUrl("/profile", { kind: "relay", machineId: STUDIO_ID }), "/kadan/api/profile");

  // Tsuchi agent paths follow the selected machine target cleanly
  assert.equal(resolveTsuchiApiUrl("/agents/kadan/resources", { kind: "default" }), "/tsuchi/api/agents/kadan/resources");
  assert.equal(resolveTsuchiApiUrl("/agents/kadan/resources", { kind: "local" }), "/__kadan_local__/tsuchi/api/agents/kadan/resources");
  assert.equal(
    resolveTsuchiApiUrl("/agents/kadan/resources", { kind: "relay", machineId: STUDIO_ID }),
    `/kadan/api/network/agents/${STUDIO_ID}/relay/tsuchi/api/agents/kadan/resources`,
  );
  assert.equal(resolveTsuchiApiUrl("/owner-auth/status", { kind: "local" }), "/tsuchi/api/owner-auth/status");
  setAgentApiTarget({ kind: "default" });
});

test("agentApiTargetForMachine and hikariBaseForMachine resolve local loopback, host default, and remote relay cleanly", () => {
  const agents = sampleAgents();

  // On Connect laptop with local agent ON, targeting itself uses direct loopback
  assert.deepEqual(
    agentApiTargetForMachine({
      targetMachineId: LAPTOP_ID,
      agents,
      desktopMode: true,
      desktopRunMode: "connect",
      thisMachineId: LAPTOP_ID,
      localAgentEnabled: true,
    }),
    { kind: "local" },
  );
  assert.equal(
    hikariBaseForMachine({
      targetMachineId: LAPTOP_ID,
      agents,
      desktopMode: true,
      desktopRunMode: "connect",
      thisMachineId: LAPTOP_ID,
      localAgentEnabled: true,
    }),
    "/__kadan_local__/hikari",
  );

  // Targeting the host server uses default server routes
  assert.deepEqual(
    agentApiTargetForMachine({
      targetMachineId: HOST_ID,
      agents,
      desktopMode: true,
      desktopRunMode: "connect",
      thisMachineId: LAPTOP_ID,
      localAgentEnabled: true,
    }),
    { kind: "default" },
  );
  assert.equal(
    hikariBaseForMachine({
      targetMachineId: HOST_ID,
      agents,
      desktopMode: true,
      desktopRunMode: "connect",
      thisMachineId: LAPTOP_ID,
      localAgentEnabled: true,
    }),
    "/hikari",
  );

  // Targeting another remote computer routes through the server relay
  assert.deepEqual(
    agentApiTargetForMachine({
      targetMachineId: STUDIO_ID,
      agents,
      desktopMode: true,
      desktopRunMode: "connect",
      thisMachineId: LAPTOP_ID,
      localAgentEnabled: true,
    }),
    { kind: "relay", machineId: STUDIO_ID },
  );
  assert.equal(
    hikariBaseForMachine({
      targetMachineId: STUDIO_ID,
      agents,
      desktopMode: true,
      desktopRunMode: "connect",
      thisMachineId: LAPTOP_ID,
      localAgentEnabled: true,
    }),
    `/kadan/api/network/agents/${STUDIO_ID}/relay/hikari`,
  );
});
