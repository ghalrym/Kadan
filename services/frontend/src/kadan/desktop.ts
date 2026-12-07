import { ApiError } from "./api";
export interface SavedServer {
  id: string;
  label: string;
  host: string;
  fallback_host?: string | null;
}

/** "host": Kadan runs its services on this computer. "connect": it uses another computer's. */
export type RunMode = "host" | "connect";

export interface KadanClientCapabilities {
  platform: "web" | "desktop" | "mobile";
  os?: "ios" | "android" | "macos" | "windows" | "linux" | "web";
  canHost: boolean;
  canRunWork: boolean;
  canSelfUpdate: boolean;
  canPickLocalFolder: boolean;
  canManageConnections: boolean;
}

export interface DesktopServerConfig {
  mode?: RunMode | null;
  /** The other computer to use in "connect" mode. */
  active_host: string;
  saved_servers: SavedServer[];
}

export interface ServerTestResult {
  ok: boolean;
  message: string;
  version?: string | null;
  app?: string | null;
  latency_ms?: number | null;
}

export interface MobilePairingPayload {
  hostName: string;
  tailscaleUrl: string;
  lanUrl: string;
  code: string;
}

declare global {
  interface Window {
    __KADAN_DESKTOP__?: boolean;
    __KADAN_CLIENT__?: Partial<KadanClientCapabilities>;
    __KADAN_PENDING_PAIR__?: string;
  }
}

export function getClientCapabilities(): KadanClientCapabilities {
  if (typeof window === "undefined") {
    return {
      platform: "web",
      os: "web",
      canHost: false,
      canRunWork: false,
      canSelfUpdate: false,
      canPickLocalFolder: false,
      canManageConnections: false,
    };
  }
  const raw = window.__KADAN_CLIENT__;
  if (raw?.platform === "mobile") {
    return {
      platform: "mobile",
      os: raw.os ?? "ios",
      canHost: false,
      canRunWork: false,
      canSelfUpdate: false,
      canPickLocalFolder: false,
      canManageConnections: raw.canManageConnections ?? true,
    };
  }
  if (raw?.platform === "desktop" || window.__KADAN_DESKTOP__) {
    return {
      platform: "desktop",
      os: raw?.os,
      canHost: raw?.canHost ?? true,
      canRunWork: raw?.canRunWork ?? true,
      canSelfUpdate: raw?.canSelfUpdate ?? true,
      canPickLocalFolder: raw?.canPickLocalFolder ?? true,
      canManageConnections: raw?.canManageConnections ?? true,
    };
  }
  return {
    platform: "web",
    os: "web",
    canHost: false,
    canRunWork: false,
    canSelfUpdate: false,
    canPickLocalFolder: false,
    canManageConnections: false,
  };
}

export function isDesktopApp(): boolean {
  return getClientCapabilities().platform === "desktop";
}

export function isMobileApp(): boolean {
  return getClientCapabilities().platform === "mobile";
}

export function canManageConnections(): boolean {
  return getClientCapabilities().canManageConnections;
}

export function buildKadanPairUri(payload: MobilePairingPayload): string {
  const params = new URLSearchParams();
  params.set("v", "1");
  if (payload.hostName.trim()) params.set("n", payload.hostName.trim());
  if (payload.tailscaleUrl.trim()) params.set("t", payload.tailscaleUrl.trim());
  if (payload.lanUrl.trim()) params.set("l", payload.lanUrl.trim());
  params.set("c", payload.code.trim());
  return `kadan://pair?${params.toString()}`;
}

export function parseKadanPairUri(raw: string): MobilePairingPayload | null {
  const trimmed = raw.trim();
  if (!trimmed.toLowerCase().startsWith("kadan://pair")) return null;
  const queryStart = trimmed.indexOf("?");
  if (queryStart < 0) return null;
  const params = new URLSearchParams(trimmed.slice(queryStart + 1));
  const code = (params.get("c") ?? "").trim();
  const tailscaleUrl = (params.get("t") ?? "").trim();
  const lanUrl = (params.get("l") ?? "").trim();
  const hostName = (params.get("n") ?? "").trim();
  if (!code || (!tailscaleUrl && !lanUrl)) return null;
  return { hostName, tailscaleUrl, lanUrl, code };
}

export async function redeemMobilePairing(
  payload: MobilePairingPayload,
): Promise<{
  configured: boolean;
  authenticated: boolean;
  is_local: boolean;
  can_setup: boolean;
  session_id: string | null;
  password_updated_at: string | null;
  active_host?: string;
  label?: string;
}> {
  const response = await fetch("/__kadan_desktop__/pair-redeem", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      host_name: payload.hostName,
      tailscale_url: payload.tailscaleUrl || null,
      lan_url: payload.lanUrl || null,
      code: payload.code,
    }),
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(
      body?.detail || "Could not connect to that computer.",
      response.status,
      body?.code,
    );
  }
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("kadan:auth-changed"));
  }
  return body;
}

export async function loginMobileApp(
  password: string,
  label?: string,
): Promise<{
  configured: boolean;
  authenticated: boolean;
  is_local: boolean;
  can_setup: boolean;
  session_id: string | null;
  password_updated_at: string | null;
}> {
  const response = await fetch("/__kadan_desktop__/mobile-login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(label ? { password, label } : { password }),
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(
      body?.detail || "Incorrect password. Try again.",
      response.status,
      body?.code,
    );
  }
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("kadan:auth-changed"));
  }
  return body;
}

export async function logoutMobileApp(): Promise<void> {
  await fetch("/__kadan_desktop__/mobile-logout", { method: "POST" }).catch(() => {});
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("kadan:auth-changed"));
  }
}

export async function consumePendingMobilePairUri(): Promise<string | null> {
  if (!isMobileApp()) return null;
  try {
    const response = await fetch("/__kadan_desktop__/pending-pair", { cache: "no-store" });
    if (!response.ok) return null;
    const body = (await response.json().catch(() => null)) as { uri?: string | null } | null;
    return body?.uri ? String(body.uri) : null;
  } catch {
    return null;
  }
}

/**
 * The picture on the clipboard, when the app has to read it for the page.
 * On Linux the app's window does not pass pasted pictures to the page.
 */
export async function readDesktopClipboardPicture(): Promise<File | null> {
  if (!isDesktopApp()) return null;
  const response = await fetch("/__kadan_desktop__/clipboard-picture", { method: "POST", cache: "no-store" });
  if (response.status !== 200) return null;
  const picture = await response.blob();
  return picture.size > 0 ? new File([picture], "Pasted picture.png", { type: "image/png" }) : null;
}

export async function getDesktopServerConfig(): Promise<DesktopServerConfig> {
  const response = await fetch("/__kadan_desktop__/config", { cache: "no-store" });
  if (!response.ok) {
    throw new ApiError("Could not read Kadan Desktop server settings.", response.status);
  }
  return (await response.json()) as DesktopServerConfig;
}

export async function saveDesktopServerConfig(
  config: DesktopServerConfig,
): Promise<DesktopServerConfig> {
  const response = await fetch("/__kadan_desktop__/config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail || "Could not save server settings.", response.status);
  }
  const saved = (await response.json()) as DesktopServerConfig;
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("kadan:auth-changed"));
  }
  return saved;
}

export interface DesktopUpdateCheck {
  current_version: string;
  latest_version: string | null;
  update_available: boolean;
  release_tag: string | null;
  release_url: string | null;
  can_self_update: boolean;
  install_kind: string;
  reason: string | null;
}

export interface DesktopInstallResult {
  ok: boolean;
  target_version: string | null;
  restarting: boolean;
  message: string;
}

export interface PendingDesktopUpdate {
  request_id: string;
  target_version: string;
  requested_at: number;
}

export interface ServerUpdateStatus {
  state: string;
  current_version: string;
  staged_version: string | null;
  message: string | null;
  pending_desktop_update: PendingDesktopUpdate | null;
}

export async function getDesktopUpdateStatus(): Promise<DesktopUpdateCheck> {
  const response = await fetch("/__kadan_desktop__/updates", { cache: "no-store" });
  if (!response.ok) {
    throw new ApiError("Could not check Kadan Desktop updates.", response.status);
  }
  return (await response.json()) as DesktopUpdateCheck;
}

export async function installDesktopUpdate(): Promise<DesktopInstallResult> {
  const response = await fetch("/__kadan_desktop__/updates/install", {
    method: "POST",
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail || "Could not install Kadan Desktop update.", response.status);
  }
  return (await response.json()) as DesktopInstallResult;
}

export interface DesktopFolderPickResult {
  path: string | null;
  cancelled: boolean;
  supported: boolean;
}

export interface DesktopSaveDownloadResult {
  saved: boolean;
  cancelled: boolean;
  path: string | null;
  filename: string | null;
  supported: boolean;
}

export async function pickDesktopFolder(): Promise<DesktopFolderPickResult> {
  if (!isDesktopApp()) {
    return { path: null, cancelled: false, supported: false };
  }
  const response = await fetch("/__kadan_desktop__/pick-folder", { method: "POST" });
  if (!response.ok) {
    return { path: null, cancelled: false, supported: false };
  }
  return (await response.json()) as DesktopFolderPickResult;
}

export async function saveDesktopDownload(
  url: string,
  filename?: string,
): Promise<DesktopSaveDownloadResult> {
  if (!isDesktopApp()) {
    return { saved: false, cancelled: false, path: null, filename: null, supported: false };
  }
  const response = await fetch("/__kadan_desktop__/save-download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, filename }),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(body?.detail || "Could not save file.", response.status);
  }
  return (await response.json()) as DesktopSaveDownloadResult;
}

export async function testDesktopServerConnection(
  host: string,
): Promise<ServerTestResult> {
  const response = await fetch("/__kadan_desktop__/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ host }),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    return {
      ok: false,
      message: body?.detail || "Can't connect to that computer.",
    };
  }
  return (await response.json()) as ServerTestResult;
}

/** Kadan's services on this computer, when the app hosts them. */
export interface HostService {
  id: "api" | "runner" | "worker";
  label: string;
  phase: "stopped" | "starting" | "running" | "error";
  message: string;
}

export interface HostSettings {
  bind_all_interfaces: boolean;
  server_port: number;
  worker_token: string;
  data_dir: string;
  auto_start_server: boolean;
  launch_at_login: boolean;
}

export interface HostStatus {
  mode: RunMode;
  status: {
    running: boolean;
    services: HostService[];
    server_local_url: string;
    worker_binary_found: boolean;
    python_runtime_found: boolean;
  };
  settings: HostSettings;
  hardware: {
    hostname: string;
    lan_ip: string | null;
    cpu_cores: number;
    total_ram_mb: number;
    available_ram_mb: number;
    gpus: { name: string; total_vram_mb: number; free_vram_mb: number }[];
  };
}

export interface HostLogEntry {
  timestamp: number;
  service: string;
  line: string;
}

async function hostRequest<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/__kadan_desktop__/host${path}`, {
      method,
      cache: "no-store",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Kadan’s app isn’t responding.", 0, "network");
  }
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new ApiError(detail?.detail || "Kadan couldn’t do that. Try again.", response.status);
  }
  return (await response.json()) as T;
}

export interface DesktopWorkComputer {
  machine_id: string;
  role: "host" | "remote";
  keep_available_in_background: boolean;
  auth_revoked: boolean;
}

export type DesktopServerState = "connected" | "auth_required" | "disconnected";

export interface DesktopConnectionStatus {
  mode: RunMode;
  active_host: string;
  server_state: DesktopServerState;
  detail: string;
  work_local_ready: boolean;
  local_active_runs: number;
  dirty_sync_pending: boolean;
  machine_id?: string;
  local_agent_enabled?: boolean;
  local_agent_ready?: boolean;
}

export interface DesktopLocalAgentStatus {
  machine_id: string;
  computer_name: string;
  mode: RunMode;
  local_agent_enabled: boolean;
  local_agent_ready: boolean;
  local_api_url: string;
  has_existing_local_data: boolean;
}

export async function getDesktopLocalAgent(): Promise<DesktopLocalAgentStatus | null> {
  if (!isDesktopApp()) return null;
  try {
    const response = await fetch("/__kadan_desktop__/local-agent", { cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as DesktopLocalAgentStatus;
  } catch {
    return null;
  }
}

export async function updateDesktopLocalAgent(
  enabled: boolean,
): Promise<DesktopLocalAgentStatus> {
  const response = await fetch("/__kadan_desktop__/local-agent", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new ApiError(
      detail?.detail || "Could not update the local agent setting.",
      response.status,
    );
  }
  const saved = (await response.json()) as DesktopLocalAgentStatus;
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("kadan:local-agent-changed", { detail: saved }));
  }
  return saved;
}

export async function getDesktopConnection(): Promise<DesktopConnectionStatus | null> {
  if (!canManageConnections()) return null;
  try {
    const response = await fetch("/__kadan_desktop__/connection", { cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as DesktopConnectionStatus;
  } catch {
    return null;
  }
}

export async function getDesktopWorkComputer(): Promise<DesktopWorkComputer | null> {
  if (!isDesktopApp()) return null;
  try {
    const response = await fetch("/__kadan_desktop__/work-computer", { cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as DesktopWorkComputer;
  } catch {
    return null;
  }
}

export async function updateDesktopWorkComputer(body: {
  keep_available_in_background: boolean;
}): Promise<DesktopWorkComputer> {
  const response = await fetch("/__kadan_desktop__/work-computer", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new ApiError(detail?.detail || "Could not update background availability.", response.status);
  }
  return (await response.json()) as DesktopWorkComputer;
}

export const getHostStatus = () => hostRequest<HostStatus>("");
export const startHost = (service?: HostService["id"]) =>
  hostRequest<HostStatus["status"]>("/start", "POST", service ? { service } : undefined);
export const stopHost = (service?: HostService["id"]) =>
  hostRequest<HostStatus["status"]>("/stop", "POST", service ? { service } : undefined);
export const restartHostService = (service: HostService["id"]) =>
  hostRequest<HostStatus["status"]>("/restart", "POST", { service });
export const getHostLogs = (service?: string) =>
  hostRequest<HostLogEntry[]>(`/logs${service ? `?service=${encodeURIComponent(service)}` : ""}`);
export const saveHostSettings = (settings: HostSettings, restart: boolean) =>
  hostRequest<HostSettings>("/settings", "PUT", { settings, restart });
