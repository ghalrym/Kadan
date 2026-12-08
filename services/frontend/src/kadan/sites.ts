import { agentPath, api, getAgentApiTarget, resolveKadanApiUrl, type AgentApiTarget } from "./api.ts";
import type { RemoteAccessStatus } from "./remoteAccess.ts";
import { itemDate } from "./spaceItems.ts";

export const KADAN_SITE_BRIDGE_CHANNEL = "kadan:site-state:v1";
export const SITE_SANDBOX_FLAGS =
  "allow-scripts allow-forms allow-downloads allow-popups allow-modals";

export type SiteSource = "agent" | "work" | "import" | "manual";

export interface SiteFileEntry {
  path: string;
  size_bytes: number;
  sha256: string;
  media_type: string;
}

export interface SiteVersion {
  id: string;
  site_id: string;
  version_number: number;
  summary: string;
  entry_file: string;
  file_count: number;
  total_bytes: number;
  source: SiteSource;
  created_at: string;
}

export interface SiteVersionDetail extends SiteVersion {
  files: SiteFileEntry[];
}

export interface Site {
  id: string;
  agent_key: string;
  slug: string;
  title: string;
  description: string;
  current_version_id: string | null;
  current_version: SiteVersion | null;
  state_revision: number;
  created_at: string;
  updated_at: string;
}

export interface SiteSessionRequest {
  version_id?: string | null;
  ttl_seconds?: number | null;
}

export interface SiteSessionResponse {
  token: string;
  site_id: string;
  slug: string;
  version_id: string | null;
  expires_at: string;
  expires_in: number;
  content_url: string;
  shell_url: string;
}

export interface SiteStateItem {
  key: string;
  value: unknown;
  size_bytes: number;
  updated_at: string;
}

export interface SiteStateEntry extends SiteStateItem {
  site_id: string;
  revision: number;
}

export interface SiteStateSnapshot {
  site_id: string;
  revision: number;
  updated_at: string | null;
  values: Record<string, unknown>;
  entries: SiteStateItem[];
  key_count: number;
  total_bytes: number;
}

export interface SiteStateKeyDeleteResult {
  site_id: string;
  key: string;
  deleted: boolean;
  revision: number;
  updated_at: string | null;
}

/** List all Sites belonging to an agent, optionally filtered by a query. */
export function listAgentSites(agentKey: string, q = ""): Promise<Site[]> {
  const trimmed = q.trim();
  const qs = trimmed ? `?q=${encodeURIComponent(trimmed)}` : "";
  return api<Site[]>(`${agentPath(agentKey)}/sites${qs}`);
}

export function getAgentSite(agentKey: string, siteId: string): Promise<Site> {
  return api<Site>(`${agentPath(agentKey)}/sites/${encodeURIComponent(siteId)}`);
}

export function deleteAgentSite(agentKey: string, siteId: string): Promise<void> {
  return api<void>(
    `${agentPath(agentKey)}/sites/${encodeURIComponent(siteId)}`,
    undefined,
    "DELETE",
  );
}

export function listSiteVersions(agentKey: string, siteId: string): Promise<SiteVersion[]> {
  return api<SiteVersion[]>(
    `${agentPath(agentKey)}/sites/${encodeURIComponent(siteId)}/versions`,
  );
}

export function rollbackSite(
  agentKey: string,
  siteId: string,
  target: { version_id: string } | { version_number: number },
): Promise<Site> {
  return api<Site>(
    `${agentPath(agentKey)}/sites/${encodeURIComponent(siteId)}/rollback`,
    target,
    "POST",
  );
}

/**
 * Request a short-lived sandboxed session for a site.
 * Uses `/kadan/api/sites/{id}/session` on the primary host, and routes through
 * the agent-scoped path when targeting a local or relayed secondary computer.
 */
export function createSiteSession(
  siteId: string,
  options?: SiteSessionRequest,
  agentKey?: string,
  target: AgentApiTarget = getAgentApiTarget(),
): Promise<SiteSessionResponse> {
  const body: SiteSessionRequest = {};
  if (options?.version_id !== undefined && options.version_id !== null) {
    body.version_id = options.version_id;
  }
  if (options?.ttl_seconds !== undefined && options.ttl_seconds !== null) {
    body.ttl_seconds = options.ttl_seconds;
  }
  const path =
    target.kind !== "default" && agentKey
      ? `${agentPath(agentKey)}/sites/${encodeURIComponent(siteId)}/session`
      : `/sites/${encodeURIComponent(siteId)}/session`;
  return api<SiteSessionResponse>(path, body, "POST", target);
}

/** Resolve the authenticated state API base URL for one site. */
export function siteStateBaseUrl(
  siteId: string,
  agentKey?: string,
  target: AgentApiTarget = getAgentApiTarget(),
): string {
  const path =
    target.kind !== "default" && agentKey
      ? `${agentPath(agentKey)}/sites/${encodeURIComponent(siteId)}/state`
      : `/sites/${encodeURIComponent(siteId)}/state`;
  return resolveKadanApiUrl(path, target);
}

/** Resolve a session's content URL for the active desktop/relay API target. */
export function resolveSiteContentUrl(
  contentUrl: string,
  target: AgentApiTarget = getAgentApiTarget(),
): string {
  if (!contentUrl.startsWith("/kadan/api/")) return contentUrl;
  if (target.kind === "local") return `/__kadan_local__${contentUrl}`;
  if (target.kind === "relay") {
    return `/kadan/api/network/agents/${encodeURIComponent(target.machineId)}/relay${contentUrl}`;
  }
  return contentUrl;
}

const TAILSCALE_ORIGIN_RE = /^https:\/\/[a-z0-9.-]+\.ts\.net(?:\/|$)/i;

/**
 * Build the private Tailscale URL (`https://<machine>.ts.net/sites/<slug>/`) when
 * Tailscale sharing is active, or `null` when sharing is off.
 */
export function buildSiteTailscaleUrl(
  slug: string,
  remoteStatus: RemoteAccessStatus | null,
  currentOrigin?: string,
): string | null {
  const cleanSlug = slug.trim();
  if (!cleanSlug) return null;
  const encoded = encodeURIComponent(cleanSlug);

  if (remoteStatus) {
    const ts = remoteStatus.tailscale;
    const isSharing = Boolean(
      ts && ts.state === "connected" && (ts.serve_enabled || ts.funnel_enabled),
    );
    if (!isSharing) return null;
    const rawBase =
      ts.https_url ||
      (ts.dns_name ? `https://${ts.dns_name.replace(/\.+$/, "")}` : null) ||
      remoteStatus.saved.tailnet_url ||
      remoteStatus.saved.public_url;
    if (!rawBase) return null;
    return `${rawBase.replace(/\/+$/, "")}/sites/${encoded}/`;
  }

  if (currentOrigin && TAILSCALE_ORIGIN_RE.test(currentOrigin)) {
    return `${currentOrigin.replace(/\/+$/, "")}/sites/${encoded}/`;
  }
  return null;
}

/** Build the same-origin shell URL (`/sites/<slug>/`) used to open a site in a new tab. */
export function buildSiteOpenUrl(slug: string, shellUrl?: string | null): string {
  if (shellUrl && shellUrl.startsWith("/sites/")) return shellUrl;
  return `/sites/${encodeURIComponent(slug.trim())}/`;
}

/** Build a full URL for the site on the current host origin (fallback when Tailscale is off). */
export function buildSiteLocalUrl(slug: string, origin?: string): string {
  const path = buildSiteOpenUrl(slug);
  if (!origin) return path;
  return `${origin.replace(/\/+$/, "")}${path}`;
}

/** Newest updated first, with title and id as deterministic tie-breakers. */
export function sortSites(sites: Site[]): Site[] {
  return [...sites].sort(
    (a, b) =>
      b.updated_at.localeCompare(a.updated_at) ||
      a.title.localeCompare(b.title) ||
      a.id.localeCompare(b.id),
  );
}

export function filterSites(sites: Site[], query: string): Site[] {
  const needle = query.trim().toLowerCase();
  const sorted = sortSites(sites);
  if (!needle) return sorted;
  return sorted.filter((site) => {
    const haystack = [
      site.title,
      site.description,
      site.slug,
      site.current_version?.summary ?? "",
    ]
      .join(" ")
      .toLowerCase();
    return haystack.includes(needle);
  });
}

const SITE_HUE_PALETTE = [336, 198, 152, 268, 22, 214, 308, 168];

/** Deterministic vibrant accent hue for a site card tile. */
export function siteHue(slug: string): number {
  let hash = 0;
  for (let i = 0; i < slug.length; i++) {
    hash = (hash * 31 + slug.charCodeAt(i)) >>> 0;
  }
  return SITE_HUE_PALETTE[hash % SITE_HUE_PALETTE.length];
}

/** "Updated today, 3:41 PM", "Updated yesterday", or "Updated Mar 4". */
export function siteUpdatedLabel(value: string, now = new Date()): string {
  const date = itemDate(value, now);
  if (date === "Yesterday") return "Updated yesterday";
  if (/\d:\d\d/.test(date)) return `Updated today, ${date}`;
  return `Updated ${date}`;
}

/** Plain summary of a site's active version count for gallery cards. */
export function siteVersionLabel(site: Pick<Site, "current_version">): string {
  const count = site.current_version?.version_number ?? 0;
  if (count <= 0) return "Not published yet";
  return count === 1 ? "1 version" : `${count} versions`;
}

/** Plain label for a single version row in history. */
export function versionTitle(versionNumber: number): string {
  return `Version ${versionNumber}`;
}

export function formatVersionTimestamp(value: string): string {
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

/** Plain-language summary line for a site card. */
export function siteSummaryText(site: Pick<Site, "description" | "current_version">): string {
  const description = site.description.trim();
  if (description) return description;
  const versionSummary = site.current_version?.summary?.trim() ?? "";
  return versionSummary;
}

/** Starter message when asking the agent to edit an existing site. */
export function buildEditSitePrompt(site: Pick<Site, "title" | "slug">): string {
  return `Please update my "${site.title}" site (/sites/${site.slug}/): `;
}

/** Starter message when asking the agent to create a new site from scratch. */
export function buildCreateSitePrompt(): string {
  return "Build me a site for ";
}
