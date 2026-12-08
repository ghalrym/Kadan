import type { PetJob, Resource } from "./types.ts";

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;
  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export type AgentApiTarget =
  | { kind: "default" }
  | { kind: "local" }
  | { kind: "relay"; machineId: string };

let currentAgentApiTarget: AgentApiTarget = { kind: "default" };

const MACHINE_SCOPED_PREFIXES = [
  "/agents",
  "/mcp",
  "/status",
  "/runners",
  "/transcriptions",
];

function isMachineScopedPath(path: string): boolean {
  return MACHINE_SCOPED_PREFIXES.some(
    (prefix) => path === prefix || path.startsWith(`${prefix}/`) || path.startsWith(`${prefix}?`),
  );
}

export function setAgentApiTarget(target: AgentApiTarget): void {
  currentAgentApiTarget = target;
}

export function getAgentApiTarget(): AgentApiTarget {
  return currentAgentApiTarget;
}

export function resolveKadanApiUrl(
  path: string,
  target: AgentApiTarget = currentAgentApiTarget,
): string {
  if (!isMachineScopedPath(path) || target.kind === "default") {
    return `/kadan/api${path}`;
  }
  if (target.kind === "local") {
    return `/__kadan_local__/kadan/api${path}`;
  }
  return `/kadan/api/network/agents/${encodeURIComponent(target.machineId)}/relay/kadan/api${path}`;
}

export function resolveTsuchiApiUrl(
  path: string,
  target: AgentApiTarget = currentAgentApiTarget,
): string {
  if (!isMachineScopedPath(path) || target.kind === "default") {
    return `/tsuchi/api${path}`;
  }
  if (target.kind === "local") {
    return `/__kadan_local__/tsuchi/api${path}`;
  }
  return `/kadan/api/network/agents/${encodeURIComponent(target.machineId)}/relay/tsuchi/api${path}`;
}

export async function api<T>(
  path: string,
  body?: unknown,
  method = "POST",
  target: AgentApiTarget = currentAgentApiTarget,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(
      resolveKadanApiUrl(path, target),
      body === undefined
        // A bodiless call is a read unless another method such as DELETE is named.
        ? method === "POST" ? {} : { method }
        : body instanceof FormData
          ? { method, body }
          : {
              method,
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body),
            },
    );
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    // Status 0: Kadan could not be reached at all.
    throw new ApiError((error as Error).message || "Network request failed", 0, "network");
  }
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const code = typeof error.code === "string" ? error.code : undefined;
    if (
      response.status === 401 &&
      (code === "auth_required" || code === "auth_not_configured") &&
      typeof window !== "undefined"
    ) {
      window.dispatchEvent(new CustomEvent("kadan:auth-required"));
    }
    throw new ApiError(
      typeof error.detail === "string"
        ? error.detail
        : response.statusText || "Request failed",
      response.status,
      code,
    );
  }
  return response.status === 204 ? (undefined as T) : response.json();
}

export const agentPath = (key: string) => `/agents/${encodeURIComponent(key)}`;

export async function allResources(
  key: string,
  kind?: string,
  q = "",
): Promise<Resource[]> {
  const rows: Resource[] = [];
  for (let offset = 0; ; offset += 200) {
    const params = new URLSearchParams({
      limit: "200",
      offset: String(offset),
      q,
    });
    if (kind) params.set("kind", kind);
    const page = await api<Resource[]>(`${agentPath(key)}/resources?${params}`);
    rows.push(...page);
    if (page.length < 200) return rows;
  }
}

export function upgradePet(key: string, petId: string, request: { id: string; expected_version: number }) {
  return api<PetJob>(`${agentPath(key)}/pets/${encodeURIComponent(petId)}/upgrade-v3`, request);
}
