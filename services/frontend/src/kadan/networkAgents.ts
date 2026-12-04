/** Client and routing helpers for Network Kadan Agents across signed-in computers. */

import { api, type AgentApiTarget } from "./api.ts";
import type { RunMode } from "./desktop.ts";
import type { PetSheet } from "./pet.ts";
import type { PetManifest } from "./types.ts";

export type NetworkAgentRole = "host" | "remote";
export type NetworkAgentModelReadiness =
  | "ready"
  | "downloading"
  | "needs_download"
  | "stopped"
  | "unknown";

export interface NetworkAgentPublic {
  machine_id: string;
  computer_name: string;
  role: NetworkAgentRole;
  agent_enabled: boolean;
  display_name: string;
  effective_display_name: string;
  online: boolean;
  last_seen_at: string | null;
  model_readiness: NetworkAgentModelReadiness;
  pet_id: string | null;
  pet_name: string | null;
  pet_hash: string | null;
  has_cached_pet: boolean;
  pet_url: string | null;
  last_agent_seq: number;
  message_count: number;
  queued_count: number;
  group_chat_participant_id: string | null;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface NetworkAgentChatMessage {
  machine_id: string;
  message_id: string;
  agent_seq: number;
  role: "user" | "assistant";
  content: string;
  client_request_id: string | null;
  sent_at: string | null;
  received_at: string;
  created_at: string;
  attachments: Record<string, unknown>[];
}

export interface NetworkAgentQueuedMessage {
  id: string;
  machine_id: string;
  client_request_id: string;
  content: string;
  attachments: Record<string, unknown>[];
  status: "queued" | "delivered" | "failed" | "cancelled";
  sent_at: string;
  delivered_at: string | null;
  delivered_message_id: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface NetworkAgentChatSnapshot {
  machine_id: string;
  last_agent_seq: number;
  messages: NetworkAgentChatMessage[];
  queued_messages: NetworkAgentQueuedMessage[];
}

export async function listNetworkAgents(
  includeDisabled = false,
): Promise<NetworkAgentPublic[]> {
  const qs = includeDisabled ? "?include_disabled=true" : "";
  return api<NetworkAgentPublic[]>(`/network/agents${qs}`);
}

export interface NetworkAgentPetRecord {
  machine_id: string;
  pet_hash: string;
  manifest: PetManifest | null;
  has_sprite: boolean;
  updated_at: string;
}

const networkPetCache = new Map<string, Promise<NetworkAgentPetRecord | null>>();

export function getNetworkAgentPet(
  machineId: string,
  petHash?: string | null,
): Promise<NetworkAgentPetRecord | null> {
  const cacheKey = `${machineId}:${petHash ?? ""}`;
  const cached = networkPetCache.get(cacheKey);
  if (cached) return cached;
  const pending = api<NetworkAgentPetRecord>(
    `/network/agents/${encodeURIComponent(machineId)}/pet`,
  ).catch(() => {
    networkPetCache.delete(cacheKey);
    return null;
  });
  networkPetCache.set(cacheKey, pending);
  return pending;
}

export function buildNetworkAgentPetSheet(
  agent: Pick<NetworkAgentPublic, "pet_url" | "pet_hash" | "has_cached_pet">,
  record: NetworkAgentPetRecord | null,
): PetSheet | null {
  if (!agent.has_cached_pet || !agent.pet_url || !record?.has_sprite || !record.manifest) {
    return null;
  }
  const versionTag = agent.pet_hash || record.pet_hash;
  const url = versionTag
    ? `${agent.pet_url}?v=${encodeURIComponent(versionTag)}`
    : agent.pet_url;
  return {
    url,
    version: record.manifest.sprite_version,
    pixelated: record.manifest.pixelated,
    animations: record.manifest.animations,
  };
}

export async function getNetworkAgent(machineId: string): Promise<NetworkAgentPublic> {
  return api<NetworkAgentPublic>(`/network/agents/${encodeURIComponent(machineId)}`);
}

export async function getNetworkAgentChat(
  machineId: string,
  afterSeq = 0,
  limit = 200,
): Promise<NetworkAgentChatSnapshot> {
  const params = new URLSearchParams({
    after_seq: String(afterSeq),
    limit: String(limit),
  });
  return api<NetworkAgentChatSnapshot>(
    `/network/agents/${encodeURIComponent(machineId)}/chat?${params}`,
  );
}

export async function sendNetworkAgentMessage(
  machineId: string,
  body: {
    client_request_id: string;
    content: string;
    sent_at?: string;
    attachments?: Record<string, unknown>[];
  },
): Promise<NetworkAgentQueuedMessage> {
  return api<NetworkAgentQueuedMessage>(
    `/network/agents/${encodeURIComponent(machineId)}/messages`,
    body,
    "POST",
  );
}

/** Determine how agent-scoped Kadan API calls should reach `targetMachineId`. */
export function agentApiTargetForMachine(params: {
  targetMachineId: string | null;
  agents: NetworkAgentPublic[];
  desktopMode: boolean;
  desktopRunMode: RunMode | null;
  thisMachineId?: string;
  localAgentEnabled?: boolean;
}): AgentApiTarget {
  const {
    targetMachineId,
    agents,
    desktopMode,
    desktopRunMode,
    thisMachineId,
    localAgentEnabled,
  } = params;
  if (
    desktopMode &&
    desktopRunMode === "connect" &&
    localAgentEnabled &&
    thisMachineId &&
    (!targetMachineId || targetMachineId === thisMachineId)
  ) {
    return { kind: "local" };
  }
  if (!targetMachineId) {
    return { kind: "default" };
  }
  if (
    desktopMode &&
    desktopRunMode === "connect" &&
    localAgentEnabled &&
    thisMachineId &&
    targetMachineId === thisMachineId
  ) {
    return { kind: "local" };
  }
  const matched = agents.find((a) => a.machine_id === targetMachineId);
  if (!matched || matched.role === "host") {
    return { kind: "default" };
  }
  return { kind: "relay", machineId: matched.machine_id };
}

/** Resolve the Hikari base URL for managing AI models on one enabled computer. */
export function hikariBaseForMachine(params: {
  targetMachineId: string | null;
  agents: NetworkAgentPublic[];
  desktopMode: boolean;
  desktopRunMode: RunMode | null;
  thisMachineId?: string;
  localAgentEnabled?: boolean;
}): string {
  const target = agentApiTargetForMachine(params);
  if (target.kind === "local") return "/__kadan_local__/hikari";
  if (target.kind === "relay") {
    return `/kadan/api/network/agents/${encodeURIComponent(target.machineId)}/relay/hikari`;
  }
  return "/hikari";
}

export function isThisDesktopAgent(
  agent: NetworkAgentPublic,
  thisMachineId?: string,
): boolean {
  return Boolean(thisMachineId && agent.machine_id === thisMachineId);
}
